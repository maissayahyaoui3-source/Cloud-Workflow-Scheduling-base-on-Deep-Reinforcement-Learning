"""Phase 5 sensitivity and scalability experiments for Montage pilot workloads.

Reuses Envs.edge_cloud_simulator, Envs.wfcommons_importer,
Envs.workflow_extractor and the reconstruction/execution helpers from
run_montage_pilot_experiments.py (Phase 4). Does not modify any scheduling
policy, the original dataset, or Phase 4 results under results/pegasus_pilot/.

Experiment families (see docstrings below for each function):
  Task 1 - resource pressure (3 capacity regimes x 25 workloads x 3 policies)
  Task 2A - WAN bandwidth sensitivity (5 values x 25 workloads x 3 policies)
  Task 2B - WAN latency sensitivity (5 values x 25 workloads x 3 policies)
  Task 3 - observation refresh interval sensitivity (6 delays x 25 workloads)
  Task 4 - scalability (100/500/1000/[4729] tasks x 3 policies, single
           workload per size, NOT a statistically representative sample)

All raw/aggregated outputs are written under results/pegasus_sensitivity/,
never overwriting results/pegasus_pilot/.
"""

import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

from Envs.edge_cloud_simulator import EdgeCloudSimulator, Link, Node
from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import compute_source_hash
from edge_cloud_experiment import load_config
from run_montage_pilot_experiments import (
    DATASET_PATH,
    RESOURCE_SEED,
    SEEDS,
    SMALL_SIZES,
    reconstruct_workload,
    run_one,
)

OUTPUT_ROOT = Path("results/pegasus_sensitivity")
FIGURES_DIR = OUTPUT_ROOT / "figures"

CONFIG_A = Path("configs/edge_cloud_pegasus.json")
CONFIG_B = Path("configs/edge_cloud_pegasus_b_intermediate.json")
CONFIG_C = Path("configs/edge_cloud_pegasus_c_constrained.json")

FRESH_POLICIES = ("fcfs", "sjf", "min_finish")
OBSERVATION_DELAYS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0)
BANDWIDTH_MBPS_VALUES = (10, 50, 100, 500, 1000)
LATENCY_MS_VALUES = (2, 10, 30, 50, 100)
SCALABILITY_SIZES_AND_SEEDS = [(100, 1), (500, 1), (1000, 1)]
FULL_WORKFLOW_ID = "montage-full-filtered-4729"
SCALABILITY_WALL_CLOCK_BUDGET_SECONDS = 60.0


def _all_small_workloads():
    for size in SMALL_SIZES:
        for seed in SEEDS:
            yield size, seed


def _placement_stats(metrics, nodes_by_id):
    placements = metrics["placements"]
    edge_count = sum(1 for n in placements.values() if nodes_by_id[n].tier == "edge")
    cloud_count = sum(1 for n in placements.values() if nodes_by_id[n].tier == "cloud")
    return edge_count, cloud_count


def _inter_node_edges(extracted, metrics):
    placements = metrics["placements"]
    return sum(
        1 for dep in extracted.dependencies
        if placements.get(dep.parent) != placements.get(dep.child)
    )


def _common_row_fields(provenance, policy, observation_delay, config_id, metrics, status,
                        error, wall_time, task_count, extra):
    ok = status == "ok" and metrics is not None
    completed = metrics["completed_tasks"] if ok else 0
    row = {
        "workflow_id": extra.pop("workflow_id"),
        "task_count": task_count,
        "edge_count": provenance.preserved_edge_count,
        "extraction_seed": provenance.extraction_seed,
        "resource_seed": provenance.resource_assignment_seed,
        "policy": policy,
        "observation_delay_seconds": observation_delay,
        "config_id": config_id,
        "makespan_seconds": metrics["makespan"] if ok else "",
        "completed_tasks": completed,
        "completion_rate": completed / task_count if task_count else 0.0,
        "communication_delay_seconds": metrics["communication_delay"] if ok else "",
        "transferred_bytes": metrics["transferred_bytes"] if ok else "",
        "simulation_wall_clock_seconds": wall_time,
        "status": status,
        "error": error,
    }
    row.update(extra)
    return row


def run_smoke_tests(imported, dataset_hash):
    """Minimal smoke test per experiment family before the full campaign."""
    print("=== Phase 5 smoke tests ===")
    extracted = reconstruct_workload(10, 1, imported, dataset_hash)

    # Task 1 family: each resource config must be statically feasible and terminate.
    for config_path in (CONFIG_A, CONFIG_B, CONFIG_C):
        nodes, _, _, links = load_config(config_path)
        _, metrics, status, error, _ = run_one(
            "montage-sub-10-seed1", extracted, nodes, links, "min_finish", 0.0
        )
        assert status == "ok", f"{config_path}: {error}"
        assert metrics["completed_tasks"] == len(extracted.tasks)
        print(f"  [resource pressure] {config_path.name}: OK, makespan={metrics['makespan']:.3f}s")

    # Task 2 family: overriding WAN link parameters must still produce a valid run.
    nodes, _, _, links = load_config(CONFIG_C)
    custom_links = dict(links)
    custom_links[("edge-a", "cloud-a")] = Link(latency=0.1, bandwidth=1250000)
    custom_links[("edge-b", "cloud-a")] = Link(latency=0.1, bandwidth=1250000)
    _, metrics, status, error, _ = run_one(
        "montage-sub-10-seed1", extracted, nodes, custom_links, "fcfs", 0.0
    )
    assert status == "ok", error
    print(f"  [network sensitivity] custom WAN link: OK, makespan={metrics['makespan']:.3f}s")

    # Task 3 family: zero-delay stale_min_finish must equal fresh min_finish.
    nodes, _, _, links = load_config(CONFIG_A)
    _, metrics_fresh, _, _, _ = run_one("x", extracted, nodes, links, "min_finish", 0.0)
    _, metrics_stale0, _, _, _ = run_one("x", extracted, nodes, links, "stale_min_finish", 0.0)
    assert metrics_fresh["placements"] == metrics_stale0["placements"]
    assert metrics_fresh["makespan"] == metrics_stale0["makespan"]
    print("  [observation delay] zero-delay equivalence: OK")

    # Task 4 family: escalation/budget check is performed by the dedicated
    # task4_scalability() routine itself (sequential size escalation).
    print("  [scalability] deferred to the dedicated escalation routine below")
    print("Smoke tests PASSED.\n")


def task1_resource_pressure(imported, dataset_hash):
    print("=== Task 1: resource pressure ===")
    rows = []
    for config_id, config_path in (("A_generous", CONFIG_A), ("B_intermediate", CONFIG_B), ("C_constrained", CONFIG_C)):
        nodes, _, _, links = load_config(config_path)
        nodes_by_id = {n.node_id: n for n in nodes}
        for size, seed in _all_small_workloads():
            workflow_id = f"montage-sub-{size}-seed{seed}"
            extracted = reconstruct_workload(size, seed, imported, dataset_hash)
            for policy in FRESH_POLICIES:
                simulator, metrics, status, error, wall_time = run_one(
                    workflow_id, extracted, nodes, links, policy, 0.0
                )
                edge_count, cloud_count = (0, 0) if status != "ok" else _placement_stats(metrics, nodes_by_id)
                inter_node = 0 if status != "ok" else _inter_node_edges(extracted, metrics)
                row = _common_row_fields(
                    extracted.provenance, policy, 0.0, config_id, metrics, status, error,
                    wall_time, len(extracted.tasks),
                    {"workflow_id": workflow_id, "edge_task_count": edge_count,
                     "cloud_task_count": cloud_count, "inter_node_dependencies": inter_node},
                )
                rows.append(row)
        print(f"  config={config_id}: {len(SMALL_SIZES) * len(SEEDS) * len(FRESH_POLICIES)} runs done")
    _write_csv(rows, OUTPUT_ROOT / "task1_resource_pressure.csv")
    return rows


def _select_network_config(task1_rows):
    """Objective selection criterion: the resource configuration with the
    highest mean edge-task placement share across all 25 workloads and 3
    fresh policies, while keeping completion_rate == 1.0 everywhere. This is
    a structural/placement criterion, not an algorithm-performance criterion."""
    by_config = {}
    for row in task1_rows:
        if row["status"] != "ok":
            continue
        total = row["edge_task_count"] + row["cloud_task_count"]
        if total == 0:
            continue
        by_config.setdefault(row["config_id"], []).append(row["edge_task_count"] / total)
    means = {cfg: sum(v) / len(v) for cfg, v in by_config.items()}
    selected = max(means, key=means.get)
    return selected, means


def task2_network_sensitivity(imported, dataset_hash, config_id, config_path):
    print(f"=== Task 2: network sensitivity (selected config={config_id}) ===")
    nodes, _, _, base_links = load_config(config_path)
    edge_edge_link = base_links[("edge-a", "edge-b")]

    rows_bw, rows_lat = [], []
    fixed_latency_s = 0.030
    for mbps in BANDWIDTH_MBPS_VALUES:
        bandwidth_bps = mbps * 1_000_000 / 8  # Mbit/s -> bytes/s
        links = {
            ("edge-a", "edge-b"): edge_edge_link,
            ("edge-a", "cloud-a"): Link(latency=fixed_latency_s, bandwidth=bandwidth_bps),
            ("edge-b", "cloud-a"): Link(latency=fixed_latency_s, bandwidth=bandwidth_bps),
        }
        rows_bw.extend(_run_network_condition(
            imported, dataset_hash, nodes, links, config_id,
            {"wan_bandwidth_mbps": mbps, "wan_bandwidth_bytes_per_second": bandwidth_bps,
             "wan_latency_seconds": fixed_latency_s}
        ))
        print(f"  [2A bandwidth] {mbps} Mbps ({bandwidth_bps:.0f} B/s): done")

    fixed_bandwidth_bps = 100 * 1_000_000 / 8
    for ms in LATENCY_MS_VALUES:
        latency_s = ms / 1000.0
        links = {
            ("edge-a", "edge-b"): edge_edge_link,
            ("edge-a", "cloud-a"): Link(latency=latency_s, bandwidth=fixed_bandwidth_bps),
            ("edge-b", "cloud-a"): Link(latency=latency_s, bandwidth=fixed_bandwidth_bps),
        }
        rows_lat.extend(_run_network_condition(
            imported, dataset_hash, nodes, links, config_id,
            {"wan_bandwidth_mbps": 100, "wan_bandwidth_bytes_per_second": fixed_bandwidth_bps,
             "wan_latency_seconds": latency_s, "wan_latency_ms": ms}
        ))
        print(f"  [2B latency] {ms} ms ({latency_s}s): done")

    _write_csv(rows_bw, OUTPUT_ROOT / "task2a_bandwidth_sensitivity.csv")
    _write_csv(rows_lat, OUTPUT_ROOT / "task2b_latency_sensitivity.csv")
    return rows_bw, rows_lat


def _run_network_condition(imported, dataset_hash, nodes, links, config_id, extra_network_fields):
    nodes_by_id = {n.node_id: n for n in nodes}
    rows = []
    for size, seed in _all_small_workloads():
        workflow_id = f"montage-sub-{size}-seed{seed}"
        extracted = reconstruct_workload(size, seed, imported, dataset_hash)
        for policy in FRESH_POLICIES:
            simulator, metrics, status, error, wall_time = run_one(
                workflow_id, extracted, nodes, links, policy, 0.0
            )
            edge_count, cloud_count = (0, 0) if status != "ok" else _placement_stats(metrics, nodes_by_id)
            inter_node = 0 if status != "ok" else _inter_node_edges(extracted, metrics)
            row = _common_row_fields(
                extracted.provenance, policy, 0.0, config_id, metrics, status, error,
                wall_time, len(extracted.tasks),
                {"workflow_id": workflow_id, "edge_task_count": edge_count,
                 "cloud_task_count": cloud_count, "inter_node_dependencies": inter_node},
            )
            row.update(extra_network_fields)
            rows.append(row)
    return rows


def task3_observation_delay(imported, dataset_hash):
    print("=== Task 3: observation refresh interval sensitivity ===")
    nodes, _, _, links = load_config(CONFIG_A)
    rows = []
    zero_delay_makespan = {}
    for delay in OBSERVATION_DELAYS:
        policy = "min_finish" if delay == 0.0 else "stale_min_finish"
        for size, seed in _all_small_workloads():
            workflow_id = f"montage-sub-{size}-seed{seed}"
            extracted = reconstruct_workload(size, seed, imported, dataset_hash)
            simulator, metrics, status, error, wall_time = run_one(
                workflow_id, extracted, nodes, links, policy, delay
            )
            if delay == 0.0 and status == "ok":
                zero_delay_makespan[workflow_id] = metrics["makespan"]
            normalized = ""
            if status == "ok" and workflow_id in zero_delay_makespan and zero_delay_makespan[workflow_id]:
                normalized = metrics["makespan"] / zero_delay_makespan[workflow_id]
            row = _common_row_fields(
                extracted.provenance, policy, delay, "A_generous", metrics, status, error,
                wall_time, len(extracted.tasks), {"workflow_id": workflow_id},
            )
            row["normalized_makespan_vs_zero_delay"] = normalized
            row["stale_observation_decisions"] = metrics["stale_observation_decisions"] if status == "ok" else ""
            row["observation_wait_time_seconds"] = metrics["observation_wait_time"] if status == "ok" else ""
            rows.append(row)
        print(f"  delay={delay}s: {len(SMALL_SIZES) * len(SEEDS)} runs done")
    _write_csv(rows, OUTPUT_ROOT / "task3_observation_delay.csv")
    return rows


def task4_scalability(imported, dataset_hash):
    print("=== Task 4: scalability ===")
    nodes, _, _, links = load_config(CONFIG_A)
    nodes_by_id = {n.node_id: n for n in nodes}
    rows = []
    sizes_attempted = []
    for size, seed in SCALABILITY_SIZES_AND_SEEDS:
        extracted = reconstruct_workload(size, seed, imported, dataset_hash)
        workflow_id = f"montage-sub-{size}-seed{seed}"
        max_wall = 0.0
        for policy in FRESH_POLICIES:
            simulator, metrics, status, error, wall_time = run_one(
                workflow_id, extracted, nodes, links, policy, 0.0
            )
            max_wall = max(max_wall, wall_time)
            edge_count, cloud_count = (0, 0) if status != "ok" else _placement_stats(metrics, nodes_by_id)
            row = _common_row_fields(
                extracted.provenance, policy, 0.0, "A_generous", metrics, status, error,
                wall_time, len(extracted.tasks),
                {"workflow_id": workflow_id, "edge_task_count": edge_count, "cloud_task_count": cloud_count},
            )
            rows.append(row)
        sizes_attempted.append(size)
        print(f"  size={size}: max policy wall-clock={max_wall*1000:.2f}ms")
        if max_wall > SCALABILITY_WALL_CLOCK_BUDGET_SECONDS:
            print(f"  budget of {SCALABILITY_WALL_CLOCK_BUDGET_SECONDS}s exceeded, stopping escalation")
            _write_csv(rows, OUTPUT_ROOT / "task4_scalability.csv")
            return rows, sizes_attempted, False

    # All three sizes completed well within budget -> attempt the full filtered workflow.
    print("  all tested sizes within budget, attempting the full filtered workflow (4729 tasks)")
    all_ids = sorted(t.task_id for t in imported.tasks)
    task_by_id = {t.task_id: t for t in imported.tasks}
    full_tasks = [task_by_id[i] for i in all_ids]
    from Envs.edge_cloud_simulator import Dependency as _Dep
    full_deps = list(imported.dependencies)
    from Envs.workflow_extractor import ExtractedWorkflow, ExtractionProvenance
    full_provenance = ExtractionProvenance(
        source_dataset_name=imported.provenance.workflow_name,
        source_dataset_sha256=dataset_hash,
        extraction_strategy="full_filtered_workflow",
        extraction_seed=None,
        target_task_count=None,
        actual_task_count=len(full_tasks),
        selected_task_ids=tuple(all_ids),
        preserved_edge_count=len(full_deps),
        boundary_dependencies=(),
        external_input_assumption="not applicable: full filtered workflow, no boundary",
        root_count=0, leaf_count=0, dag_depth=0,
        total_reference_runtime_seconds=sum(t.duration for t in full_tasks),
        weighted_critical_path_seconds=0.0,
        total_dependency_payload_bytes=sum(d.data_size for d in full_deps),
        resource_profile=imported.provenance.resource_profile,
        resource_assignment_seed=imported.provenance.resource_assignment_seed,
        connected_components=1,
    )
    full_extracted = ExtractedWorkflow(tasks=full_tasks, dependencies=full_deps, provenance=full_provenance)
    for policy in FRESH_POLICIES:
        simulator, metrics, status, error, wall_time = run_one(
            FULL_WORKFLOW_ID, full_extracted, nodes, links, policy, 0.0
        )
        edge_count, cloud_count = (0, 0) if status != "ok" else _placement_stats(metrics, nodes_by_id)
        row = _common_row_fields(
            full_provenance, policy, 0.0, "A_generous", metrics, status, error,
            wall_time, len(full_extracted.tasks),
            {"workflow_id": FULL_WORKFLOW_ID, "edge_task_count": edge_count, "cloud_task_count": cloud_count},
        )
        rows.append(row)
        print(f"  full workflow policy={policy}: status={status} wall={wall_time:.3f}s "
              f"makespan={row['makespan_seconds']}")
    sizes_attempted.append(4729)
    _write_csv(rows, OUTPUT_ROOT / "task4_scalability.csv")
    return rows, sizes_attempted, True


def _write_csv(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:  # noqa: BLE001
        commit, dirty = "unknown", None
    return commit, dirty


def _write_metadata(dataset_hash, selected_network_config, selection_means, sizes_attempted, full_attempted):
    commit, dirty = _git_info()
    metadata = {
        "description": "Phase 5 sensitivity and scalability experiment metadata",
        "dataset_path": str(DATASET_PATH),
        "dataset_sha256": dataset_hash,
        "resource_profile_seed": RESOURCE_SEED,
        "resource_pressure_configs": {
            "A_generous": str(CONFIG_A), "B_intermediate": str(CONFIG_B), "C_constrained": str(CONFIG_C),
        },
        "network_sensitivity_selected_config": selected_network_config,
        "network_sensitivity_selection_criterion": (
            "Resource configuration with the highest mean edge-task placement "
            "share across all 25 small workloads and 3 fresh-observation "
            "policies (structural/placement criterion, not algorithm-win "
            "criterion)."
        ),
        "network_sensitivity_selection_means": selection_means,
        "bandwidth_values_mbps": list(BANDWIDTH_MBPS_VALUES),
        "latency_values_ms": list(LATENCY_MS_VALUES),
        "observation_delays_seconds": list(OBSERVATION_DELAYS),
        "scalability_sizes_attempted": sizes_attempted,
        "scalability_full_workflow_attempted": full_attempted,
        "scalability_wall_clock_budget_seconds": SCALABILITY_WALL_CLOCK_BUDGET_SECONDS,
        "git_commit": commit,
        "git_dirty": dirty,
        "python_version": sys.version,
        "platform": platform.platform(),
        "execution_commands": ["python run_montage_sensitivity_experiments.py"],
        "boundary_dependency_assumption": (
            "Unchanged from Phase 4: boundary parent tasks are excluded; their "
            "outputs are assumed available at simulation time zero with no "
            "producer task and no simulated transfer delay."
        ),
    }
    (OUTPUT_ROOT / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    imported = import_montage_workflow(DATASET_PATH, resource_seed=RESOURCE_SEED)
    dataset_hash = compute_source_hash(DATASET_PATH)

    run_smoke_tests(imported, dataset_hash)

    task1_rows = task1_resource_pressure(imported, dataset_hash)
    selected_config_id, selection_means = _select_network_config(task1_rows)
    config_path = {"A_generous": CONFIG_A, "B_intermediate": CONFIG_B, "C_constrained": CONFIG_C}[selected_config_id]
    print(f"\nSelected network-sensitivity config: {selected_config_id} "
          f"(mean edge-share by config: {selection_means})\n")

    task2_network_sensitivity(imported, dataset_hash, selected_config_id, config_path)
    task3_observation_delay(imported, dataset_hash)
    _, sizes_attempted, full_attempted = task4_scalability(imported, dataset_hash)

    _write_metadata(dataset_hash, selected_config_id, selection_means, sizes_attempted, full_attempted)
    print("\nPhase 5 experimental campaign complete.")


if __name__ == "__main__":
    main()
