"""Phase 6, Task 6/7/8 — Controlled independent vs. joint co-scheduling campaign.

Compares three task-node decision strategies, implemented with the minimum
necessary additions to Envs/edge_cloud_simulator.py (see CHANGELOG at the top
of that file's run() method):

  - independent_fcfs_min_finish : sequential task selection (FCFS priority),
    then node selection minimizing estimated finish time for that one task.
  - independent_sjf_min_finish  : sequential task selection (SJF priority),
    then node selection minimizing estimated finish time for that one task.
  - joint_min_finish            : documented alias of the pre-existing
    min_finish policy, which already evaluates every feasible (task, node)
    pair and picks the global minimum estimated finish time.

Reuses reconstruct_workload/run_one from run_montage_pilot_experiments.py so
resource assignments, workload reconstruction and verification are identical
to Phase 4/5. Does not modify the dataset, the extractor, or any existing
policy. Does not overwrite results/pegasus_pilot/ or results/pegasus_sensitivity/.
"""

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from edge_cloud_experiment import load_config
from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import compute_source_hash
from run_montage_pilot_experiments import (
    DATASET_PATH,
    RESOURCE_SEED,
    SEEDS,
    SMALL_SIZES,
    reconstruct_workload,
    run_one,
)

OUTPUT_ROOT = Path("results/pegasus_coscheduling")
TRACES_DIR = OUTPUT_ROOT / "traces"

CONFIGS = {
    "A_generous": Path("configs/edge_cloud_pegasus.json"),
    "C_constrained": Path("configs/edge_cloud_pegasus_c_constrained.json"),
}

STRATEGIES = ("independent_fcfs_min_finish", "independent_sjf_min_finish", "joint_min_finish")

SOURCE_FILES_FOR_HASH = [
    "Envs/edge_cloud_simulator.py",
    "Envs/wfcommons_importer.py",
    "Envs/workflow_extractor.py",
    "edge_cloud_experiment.py",
    "run_montage_pilot_experiments.py",
    "run_coscheduling_experiments.py",
    "analyze_coscheduling_results.py",
    "validate_coscheduling_examples.py",
    "configs/edge_cloud_pegasus.json",
    "configs/edge_cloud_pegasus_c_constrained.json",
]


def _workflow_id(size, seed):
    return f"montage-sub-{size}-seed{seed}"


def smoke_test(imported, dataset_hash):
    print("=== Smoke test: independent vs joint strategies on montage-sub-10-seed1 ===")
    extracted = reconstruct_workload(10, 1, imported, dataset_hash)
    for config_name, config_path in CONFIGS.items():
        nodes, _, _, links = load_config(config_path)
        for strategy in STRATEGIES:
            simulator, metrics, status, error, wall_time = run_one(
                _workflow_id(10, 1), extracted, nodes, links, strategy, observation_delay=0.0
            )
            assert status == "ok", f"{config_name}/{strategy} failed: {error}"
            assert metrics["completed_tasks"] == len(extracted.tasks)
            for node_id, state in simulator.nodes.items():
                assert state.available_cpu <= state.spec.cpu_capacity + 1e-9
                assert state.available_memory <= state.spec.memory_capacity + 1e-9
                assert state.available_cpu >= -1e-9
                assert state.available_memory >= -1e-9
            for dep in extracted.dependencies:
                parent_finish = metrics["task_finish_times"][dep.parent]
                child_start = metrics["task_start_times"][dep.child]
                assert child_start + 1e-9 >= parent_finish
            print(
                f"  {config_name:14s} {strategy:28s} makespan={metrics['makespan']:8.3f}s "
                f"pairs_evaluated={metrics['candidate_pairs_evaluated']:5d} wall={wall_time*1000:.2f}ms"
            )
    # Static feasibility and termination for the constrained config across all 25 workloads.
    nodes_c, _, _, links_c = load_config(CONFIGS["C_constrained"])
    for size in SMALL_SIZES:
        for seed in SEEDS:
            extracted = reconstruct_workload(size, seed, imported, dataset_hash)
            for strategy in STRATEGIES:
                _, metrics, status, error, _ = run_one(
                    _workflow_id(size, seed), extracted, nodes_c, links_c, strategy, 0.0
                )
                assert status == "ok", f"feasibility check failed: {size}/{seed}/{strategy}: {error}"
                assert metrics["completed_tasks"] == len(extracted.tasks)
    print("Smoke test PASSED: all invariants hold for both configs and all three strategies.\n")


def run_campaign(imported, dataset_hash):
    print("=== Controlled campaign: 25 workloads x 2 configs x 3 strategies = 150 runs ===")
    rows = []
    experiment_id = 0
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    representative_done = set()

    for config_name, config_path in CONFIGS.items():
        nodes, _, _, links = load_config(config_path)
        for size in SMALL_SIZES:
            for seed in SEEDS:
                workflow_id = _workflow_id(size, seed)
                extracted = reconstruct_workload(size, seed, imported, dataset_hash)
                provenance = extracted.provenance
                for strategy in STRATEGIES:
                    experiment_id += 1
                    simulator, metrics, status, error, wall_time = run_one(
                        workflow_id, extracted, nodes, links, strategy, observation_delay=0.0
                    )
                    rows.append(_result_row(
                        experiment_id, workflow_id, config_name, dataset_hash, provenance,
                        strategy, metrics, status, error, wall_time, len(extracted.tasks)
                    ))
                    # Save a full task-level trace for one representative small
                    # workload and one representative large workload per config.
                    key = (config_name, size)
                    if size in (10, 50) and seed == 1 and key not in representative_done:
                        _write_trace_csv(simulator.trace, config_name, workflow_id, strategy)
                if seed == SEEDS[-1] and size in (10, 50):
                    representative_done.add((config_name, size))
            print(f"  {config_name}: size={size} done ({len(SEEDS)} workloads x {len(STRATEGIES)} strategies)")

    assert experiment_id == 150, f"expected 150 runs, got {experiment_id}"
    failed = [r for r in rows if r["status"] != "ok"]
    print(f"\nTotal runs: {experiment_id}, failed: {len(failed)}")
    return rows


def _result_row(experiment_id, workflow_id, config_name, dataset_hash, provenance,
                 strategy, metrics, status, error, wall_time, task_count):
    ok = status == "ok" and metrics is not None
    completed = metrics["completed_tasks"] if ok else 0
    completion_rate = completed / task_count if task_count else 0.0
    cpu_util = mem_util = None
    edge_count = cloud_count = inter_node_deps = ""
    if ok:
        if metrics["node_utilization"]:
            cpu_values = [v["cpu"] for v in metrics["node_utilization"].values()]
            mem_values = [v["memory"] for v in metrics["node_utilization"].values()]
            cpu_util = sum(cpu_values) / len(cpu_values)
            mem_util = sum(mem_values) / len(mem_values)
        placements = metrics["placements"]
        # node tiers are not in metrics directly; infer via node_id naming
        # convention used in configs (edge-*/cloud-*), consistent with Phase
        # 4/5 analysis scripts.
        edge_count = sum(1 for n in placements.values() if n.startswith("edge"))
        cloud_count = sum(1 for n in placements.values() if n.startswith("cloud"))
    return {
        "experiment_id": experiment_id,
        "workflow_id": workflow_id,
        "config_id": config_name,
        "source_dataset_sha256": dataset_hash,
        "extraction_seed": provenance.extraction_seed,
        "resource_seed": provenance.resource_assignment_seed,
        "task_count": task_count,
        "edge_count_dependency": provenance.preserved_edge_count,
        "dag_depth": provenance.dag_depth,
        "strategy": strategy,
        "makespan_seconds": metrics["makespan"] if ok else "",
        "completed_tasks": completed,
        "completion_rate": completion_rate,
        "mean_cpu_utilization": cpu_util if cpu_util is not None else "",
        "mean_memory_utilization": mem_util if mem_util is not None else "",
        "communication_delay_seconds": metrics["communication_delay"] if ok else "",
        "transferred_bytes": metrics["transferred_bytes"] if ok else "",
        "edge_task_count": edge_count,
        "cloud_task_count": cloud_count,
        "candidate_pairs_evaluated": metrics["candidate_pairs_evaluated"] if ok else "",
        "simulation_wall_clock_seconds": wall_time,
        "status": status,
        "error": error,
    }


def _write_trace_csv(trace, config_name, workflow_id, strategy):
    if not trace:
        return
    path = TRACES_DIR / f"trace_{config_name}_{workflow_id}_{strategy}.csv"
    fieldnames = sorted({key for event in trace for key in event})
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for event in trace:
            writer.writerow(event)


def _write_results_csv(rows):
    path = OUTPUT_ROOT / "coscheduling_results.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        dirty = bool(status.strip())
    except Exception:  # noqa: BLE001
        commit, dirty, status = "unknown", None, ""
    return commit, dirty, status.strip().splitlines()


def _sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _package_version(name):
    try:
        module = __import__(name)
        return getattr(module, "__version__", "unknown")
    except ImportError:
        return "not installed"


def _write_metadata(dataset_hash):
    commit, dirty, status_lines = _git_info()
    metadata = {
        "description": "Phase 6 independent vs joint co-scheduling campaign metadata",
        "dataset_path": str(DATASET_PATH),
        "dataset_sha256": dataset_hash,
        "resource_profile_seed": RESOURCE_SEED,
        "configs": {name: str(path) for name, path in CONFIGS.items()},
        "workload_sizes": list(SMALL_SIZES),
        "seeds_per_size": list(SEEDS),
        "strategies": list(STRATEGIES),
        "observation_delay_seconds": 0.0,
        "total_runs": 150,
        "provenance": {
            "git_commit": commit,
            "git_working_tree_dirty": dirty,
            "git_status_porcelain": status_lines,
            "source_code_sha256": {
                f: _sha256_of(f) for f in SOURCE_FILES_FOR_HASH if Path(f).exists()
            },
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": _package_version("numpy"),
            "matplotlib_version": _package_version("matplotlib"),
        },
        "execution_commands": [
            "python run_coscheduling_experiments.py",
            "python analyze_coscheduling_results.py",
            "python validate_coscheduling_examples.py",
        ],
    }
    (OUTPUT_ROOT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )


def main():
    imported = import_montage_workflow(DATASET_PATH, resource_seed=RESOURCE_SEED)
    dataset_hash = compute_source_hash(DATASET_PATH)

    smoke_test(imported, dataset_hash)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = run_campaign(imported, dataset_hash)
    path = _write_results_csv(rows)
    _write_metadata(dataset_hash)
    print(f"\nWrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
