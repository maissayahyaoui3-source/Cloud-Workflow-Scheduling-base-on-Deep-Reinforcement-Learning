"""Phase 7, Task 8 -- Controlled observation/admission pilot experiment.

Compares `legacy_intersection` (historical, default) with
`observed_only_admission` (Phase 7) under three observation refresh
intervals (0s, 5s, 20s), using the Joint Minimum Finish decision criterion,
on a small subset of the existing Montage-derived pilot workloads (sizes
10/30/50, 3 workloads each, configuration C only), per the approved plan:

  3 sizes x 3 workloads x 1 config(C) x 3 delays x 2 modes = 54 simulations.

Reuses reconstruct_workload from run_montage_pilot_experiments.py (same
workload reconstruction/verification as Phase 4-6). Does not modify the
dataset, the extractor, or any existing policy. Writes outputs only under
results/pegasus_observation_admission/, never overwriting Phase 4/5/6 outputs.
"""

import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from Envs.edge_cloud_simulator import EdgeCloudSimulator
from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import compute_source_hash
from edge_cloud_experiment import load_config
from run_montage_pilot_experiments import DATASET_PATH, reconstruct_workload

OUTPUT_ROOT = Path("results/pegasus_observation_admission")
TRACES_DIR = OUTPUT_ROOT / "traces"

CONFIG_PATH = Path("configs/edge_cloud_pegasus_c_constrained.json")
CONFIG_LABEL = "C_constrained"

SIZES = (10, 30, 50)
SEEDS = (1, 2, 3)
DELAYS = (0.0, 5.0, 20.0)
MODES = ("legacy_intersection", "observed_only_admission")
POLICY = "joint_min_finish"

SOURCE_FILES_FOR_HASH = [
    "Envs/edge_cloud_simulator.py",
    "Envs/wfcommons_importer.py",
    "Envs/workflow_extractor.py",
    "edge_cloud_experiment.py",
    "run_montage_pilot_experiments.py",
    "run_observation_admission_experiments.py",
    "configs/edge_cloud_pegasus_c_constrained.json",
]


def _workflow_id(size, seed):
    return f"montage-sub-{size}-seed{seed}"


def run_one(extracted, nodes, links, policy, observation_delay, observation_mode):
    sim_nodes = [replace(n) for n in nodes]
    sim_tasks = [replace(t) for t in extracted.tasks]
    sim_deps = [replace(d) for d in extracted.dependencies]
    simulator = EdgeCloudSimulator(
        sim_nodes, sim_tasks, sim_deps, links=dict(links),
        observation_delay=observation_delay, observation_mode=observation_mode,
    )
    start_wall = time.perf_counter()
    status, error, metrics = "ok", "", None
    try:
        metrics = simulator.run(policy=policy)
    except Exception as exc:  # noqa: BLE001 - record failures, do not hide them
        status, error = "failed", f"{type(exc).__name__}: {exc}"
    wall_time = time.perf_counter() - start_wall
    return simulator, metrics, status, error, wall_time


def smoke_test(imported, dataset_hash, nodes, links):
    print("=== Smoke test (montage-sub-10-seed1, both modes, delay=0) ===")
    extracted = reconstruct_workload(10, 1, imported, dataset_hash)
    for mode in MODES:
        simulator, metrics, status, error, _ = run_one(
            extracted, nodes, links, POLICY, 0.0, mode
        )
        assert status == "ok", f"{mode} failed: {error}"
        assert metrics["completed_tasks"] == len(extracted.tasks)
        for node_id, state in simulator.nodes.items():
            assert state.available_cpu <= state.spec.cpu_capacity + 1e-9
            assert state.available_memory <= state.spec.memory_capacity + 1e-9
            assert state.available_cpu >= -1e-9 and state.available_memory >= -1e-9
        for dep in extracted.dependencies:
            parent_finish = metrics["task_finish_times"][dep.parent]
            child_start = metrics["task_start_times"][dep.child]
            assert child_start + 1e-9 >= parent_finish
        print(f"  [OK] {mode}: makespan={metrics['makespan']:.3f}s "
              f"accepted={metrics['admissions_accepted']} rejected={metrics['admissions_rejected']}")
    print("Smoke test PASSED.\n")


def main():
    imported = import_montage_workflow(DATASET_PATH)
    dataset_hash = compute_source_hash(DATASET_PATH)
    nodes, _, _, links = load_config(CONFIG_PATH)

    smoke_test(imported, dataset_hash, nodes, links)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    TRACES_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    n_ok = n_failed = 0
    for size in SIZES:
        for seed in SEEDS:
            workflow_id = _workflow_id(size, seed)
            extracted = reconstruct_workload(size, seed, imported, dataset_hash)
            for delay in DELAYS:
                for mode in MODES:
                    simulator, metrics, status, error, wall_time = run_one(
                        extracted, nodes, links, POLICY, delay, mode
                    )
                    if status == "ok":
                        n_ok += 1
                        cpu_utils = [v["cpu"] for v in metrics["node_utilization"].values()]
                        mem_utils = [v["memory"] for v in metrics["node_utilization"].values()]
                        row = {
                            "workflow_id": workflow_id, "size": size, "seed": seed,
                            "config": CONFIG_LABEL, "policy": POLICY,
                            "observation_delay": delay, "observation_mode": mode,
                            "status": status, "error": "",
                            "makespan": metrics["makespan"],
                            "completed_tasks": metrics["completed_tasks"],
                            "task_count": metrics["task_count"],
                            "completion_rate": metrics["completed_tasks"] / metrics["task_count"],
                            "communication_delay": metrics["communication_delay"],
                            "transferred_bytes": metrics["transferred_bytes"],
                            "stale_observation_decisions": metrics["stale_observation_decisions"],
                            "observation_wait_time": metrics["observation_wait_time"],
                            "candidate_pairs_evaluated": metrics["candidate_pairs_evaluated"],
                            "admissions_accepted": metrics["admissions_accepted"],
                            "admissions_rejected": metrics["admissions_rejected"],
                            "rejection_reasons": json.dumps(metrics["rejection_reasons"]),
                            "mean_cpu_utilization": sum(cpu_utils) / len(cpu_utils),
                            "mean_memory_utilization": sum(mem_utils) / len(mem_utils),
                            "wall_time_seconds": wall_time,
                        }
                        if seed == 1:
                            trace_path = TRACES_DIR / (
                                f"trace_{CONFIG_LABEL}_{workflow_id}_delay{delay}_{mode}.csv"
                            )
                            with trace_path.open("w", newline="", encoding="utf-8") as fh:
                                writer = csv.DictWriter(
                                    fh, fieldnames=sorted({k for e in simulator.trace for k in e})
                                )
                                writer.writeheader()
                                for event in simulator.trace:
                                    writer.writerow(event)
                    else:
                        n_failed += 1
                        row = {
                            "workflow_id": workflow_id, "size": size, "seed": seed,
                            "config": CONFIG_LABEL, "policy": POLICY,
                            "observation_delay": delay, "observation_mode": mode,
                            "status": status, "error": error,
                        }
                    rows.append(row)
                    print(f"  {workflow_id} delay={delay:>4} mode={mode:<24} -> {status}"
                          + (f" makespan={row.get('makespan'):.2f} rej={row.get('admissions_rejected')}"
                             if status == "ok" else f" ERROR={error}"))

    fieldnames = sorted({k for row in rows for k in row})
    results_csv = OUTPUT_ROOT / "observation_admission_results.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip())
    except Exception:
        commit, dirty = "unknown", True

    source_hashes = {}
    for rel_path in SOURCE_FILES_FOR_HASH:
        p = Path(rel_path)
        if p.exists():
            source_hashes[rel_path] = hashlib.sha256(p.read_bytes()).hexdigest()

    metadata = {
        "phase": 7,
        "description": "Observation/admission controlled pilot: legacy_intersection vs observed_only_admission",
        "dataset_sha256": dataset_hash,
        "resource_config": str(CONFIG_PATH),
        "sizes": list(SIZES), "seeds": list(SEEDS), "delays": list(DELAYS), "modes": list(MODES),
        "policy": POLICY,
        "total_runs": len(rows), "ok": n_ok, "failed": n_failed,
        "git_commit": commit, "git_dirty": dirty,
        "python_version": sys.version, "platform": platform.platform(),
        "source_hashes": source_hashes,
        "execution_command": "python run_observation_admission_experiments.py",
    }
    (OUTPUT_ROOT / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\n=== Campaign complete: {n_ok} ok / {n_failed} failed out of {len(rows)} runs ===")
    print(f"Results written to {results_csv}")


if __name__ == "__main__":
    main()
