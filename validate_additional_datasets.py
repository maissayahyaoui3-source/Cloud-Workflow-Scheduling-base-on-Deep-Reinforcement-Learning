"""Phase 9, dataset-preparation Task 3 -- structural and statistical
validation of the additional WfCommons/Pegasus execution instances acquired
by ``acquire_additional_wfcommons_datasets.py``.

For every new instance (and, for comparison only, the existing
``datasets/pegasus/montage.json``), this script:

  - re-imports it through the EXISTING, UNMODIFIED
    ``Envs.wfcommons_importer.import_montage_workflow`` (schema compatibility
    check: if it imports without raising ``WfCommonsImportError``, the
    dataset is structurally compatible; the importer itself already enforces
    ID uniqueness, parent/child consistency, referenced-file existence and
    DAG acyclicity -- Task 3's "validate DAG acyclicity, task durations,
    dependencies" requirement is therefore satisfied by reuse, not
    reimplementation);
  - computes task-count, DAG depth/width, in/out-degree distributions, task
    duration statistics, dependency payload statistics;
  - records provenance (URL, source revision, filename, schema version,
    SHA-256) from ``datasets/pegasus/additional/acquisition_manifest.json``;
  - explicitly separates MEASURED attributes (task durations from
    ``runtimeInSeconds``, dependency payloads from ``sizeInBytes``) from
    SYNTHETIC ones (CPU/memory, assigned by
    ``Envs.wfcommons_importer.assign_synthetic_resources``, same mechanism
    already used and documented for the original Montage dataset) -- no
    resource "feasibility" claim is made beyond "schedulable under the
    existing reference cluster configuration", checked by comparing demand
    ranges against the committed ``configs/edge_cloud_pegasus_c_constrained.json``
    node capacities.

Produces:
  - ``descriptionFiles/PHASE9_ADDITIONAL_DATASETS_VALIDATION.json`` (full
    per-dataset structured report);
  - ``descriptionFiles/PHASE9_DATASET_STATISTICS.csv`` (one row per dataset,
    including the original Montage instance, for direct comparison).

Does not modify any dataset file. Does not use any PPO result to decide
inclusion or exclusion.
"""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from Envs.wfcommons_importer import WfCommonsImportError, import_montage_workflow
from Envs.workflow_extractor import compute_source_hash

ADDITIONAL_MANIFEST = Path("datasets/pegasus/additional/acquisition_manifest.json")
EXISTING_MONTAGE = Path("datasets/pegasus/montage.json")
REFERENCE_CLUSTER_CONFIG = Path("configs/edge_cloud_pegasus_c_constrained.json")

OUTPUT_JSON = Path("descriptionFiles/PHASE9_ADDITIONAL_DATASETS_VALIDATION.json")
OUTPUT_CSV = Path("descriptionFiles/PHASE9_DATASET_STATISTICS.csv")


def _degree_stats(tasks, dependencies):
    out_degree = defaultdict(int)
    in_degree = defaultdict(int)
    for dep in dependencies:
        out_degree[dep.parent] += 1
        in_degree[dep.child] += 1
    all_ids = [t.task_id for t in tasks]
    out_values = [out_degree.get(tid, 0) for tid in all_ids]
    in_values = [in_degree.get(tid, 0) for tid in all_ids]
    roots = sum(1 for v in in_values if v == 0)
    leaves = sum(1 for v in out_values if v == 0)
    return {
        "max_out_degree": max(out_values) if out_values else 0,
        "max_in_degree": max(in_values) if in_values else 0,
        "mean_out_degree": statistics.fmean(out_values) if out_values else 0.0,
        "mean_in_degree": statistics.fmean(in_values) if in_values else 0.0,
        "root_count": roots,
        "leaf_count": leaves,
    }


def _dag_depth_and_width(tasks, dependencies):
    children = defaultdict(list)
    parents = defaultdict(list)
    for dep in dependencies:
        children[dep.parent].append(dep.child)
        parents[dep.child].append(dep.parent)
    task_ids = [t.task_id for t in tasks]
    indegree = {tid: len(parents.get(tid, [])) for tid in task_ids}
    ready = [tid for tid in task_ids if indegree[tid] == 0]
    depth = {tid: 0 for tid in ready}
    layer_width = defaultdict(int)
    queue = list(ready)
    processed = 0
    while queue:
        current = queue.pop()
        processed += 1
        layer_width[depth[current]] += 1
        for child in children.get(current, []):
            depth[child] = max(depth.get(child, 0), depth[current] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    dag_depth = (max(depth.values()) + 1) if depth else (1 if task_ids else 0)
    max_width = max(layer_width.values()) if layer_width else 0
    return dag_depth, max_width


def _resource_feasibility(tasks, reference_cluster_path):
    """Compares the synthetic per-task CPU/memory demand range against the
    committed reference cluster's node capacities -- NOT a claim that the
    measured task durations or payloads are "feasible" in any other sense."""
    from edge_cloud_experiment import load_config
    nodes, _, _, _ = load_config(reference_cluster_path)
    max_node_cpu = max(n.cpu_capacity for n in nodes)
    max_node_memory = max(n.memory_capacity for n in nodes)
    max_task_cpu = max((t.cpu for t in tasks), default=0.0)
    max_task_memory = max((t.memory for t in tasks), default=0.0)
    return {
        "max_task_cpu_demand": max_task_cpu,
        "max_task_memory_demand": max_task_memory,
        "max_reference_node_cpu_capacity": max_node_cpu,
        "max_reference_node_memory_capacity": max_node_memory,
        "every_task_fits_largest_node": (
            max_task_cpu <= max_node_cpu and max_task_memory <= max_node_memory
        ),
    }


def validate_one(label, family, path, provenance_extra):
    result = {"label": label, "family": family, "path": str(path).replace("\\", "/"), **provenance_extra}
    try:
        imported = import_montage_workflow(path)
    except WfCommonsImportError as exc:
        result["importer_compatible"] = False
        result["importer_error"] = str(exc)
        return result

    tasks, deps = imported.tasks, imported.dependencies
    durations = [t.duration for t in tasks]
    payloads = [d.data_size for d in deps]
    dag_depth, max_width = _dag_depth_and_width(tasks, deps)
    degree = _degree_stats(tasks, deps)
    feasibility = _resource_feasibility(tasks, REFERENCE_CLUSTER_CONFIG)

    result.update({
        "importer_compatible": True,
        "source_sha256": compute_source_hash(path),
        "workflow_name": imported.provenance.workflow_name,
        "schema_version": imported.provenance.schema_version,
        "recorded_makespan_seconds": imported.provenance.recorded_makespan_seconds,
        "original_task_count": imported.provenance.original_task_count,
        "excluded_task_count": imported.provenance.excluded_task_count,
        "imported_task_count": len(tasks),
        "dependency_count": len(deps),
        "dag_depth": dag_depth,
        "max_layer_width": max_width,
        **degree,
        "duration_seconds": {
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
            "mean": statistics.fmean(durations) if durations else None,
            "median": statistics.median(durations) if durations else None,
            "stdev": statistics.pstdev(durations) if len(durations) > 1 else 0.0,
            "zero_count": sum(1 for d in durations if d == 0.0),
            "missing_or_invalid_count": sum(
                1 for d in durations if d is None or d < 0
            ),
        },
        "dependency_payload_bytes": {
            "min": min(payloads) if payloads else None,
            "max": max(payloads) if payloads else None,
            "mean": statistics.fmean(payloads) if payloads else None,
            "total": sum(payloads) if payloads else 0.0,
            "zero_count": sum(1 for p in payloads if p == 0.0),
        },
        "measured_vs_synthetic": {
            "measured": ["Task.duration (runtimeInSeconds)", "Dependency.data_size (sum of shared file sizeInBytes)"],
            "synthetic": ["Task.cpu", "Task.memory (assign_synthetic_resources, documented in Envs/wfcommons_importer.py)"],
        },
        "resource_feasibility_vs_reference_cluster": feasibility,
    })
    return result


def main():
    acquisition = json.loads(ADDITIONAL_MANIFEST.read_text(encoding="utf-8"))
    reports = []

    existing_sha = compute_source_hash(EXISTING_MONTAGE)
    reports.append(validate_one(
        "montage-existing-10d-001 (Phase 1-8 primary dataset, kept unchanged)",
        "montage", EXISTING_MONTAGE,
        {
            "source_url": "https://raw.githubusercontent.com/wfcommons/WfInstances/main/pegasus/montage/montage-chameleon-2mass-10d-001.json",
            "source_commit_ref": "main", "acquired_sha256": existing_sha,
            "role": "development (Phases 1-8), NOT part of the held-out test set",
        },
    ))

    for entry in acquisition["datasets"]:
        reports.append(validate_one(
            entry["filename"], entry["family"], Path(entry["local_path"]),
            {
                "source_url": entry["source_url"], "source_commit_ref": entry["source_commit_ref"],
                "acquired_sha256": entry["sha256"],
                "role": "reserved_test_candidate (final held-out test set only)",
            },
        ))

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps({
        "reference_cluster_config": str(REFERENCE_CLUSTER_CONFIG),
        "datasets": reports,
    }, indent=2), encoding="utf-8")

    fieldnames = [
        "label", "family", "role", "schema_version", "importer_compatible",
        "original_task_count", "excluded_task_count", "imported_task_count", "dependency_count",
        "dag_depth", "max_layer_width", "max_in_degree", "max_out_degree",
        "mean_in_degree", "mean_out_degree", "root_count", "leaf_count",
        "duration_mean_s", "duration_median_s", "duration_stdev_s",
        "payload_mean_bytes", "payload_total_bytes",
        "recorded_makespan_seconds", "every_task_fits_largest_node", "source_sha256",
    ]
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in reports:
            if not r.get("importer_compatible"):
                writer.writerow({"label": r["label"], "family": r["family"], "importer_compatible": False})
                continue
            writer.writerow({
                "label": r["label"], "family": r["family"], "role": r.get("role"),
                "schema_version": r["schema_version"], "importer_compatible": True,
                "original_task_count": r["original_task_count"],
                "excluded_task_count": r["excluded_task_count"],
                "imported_task_count": r["imported_task_count"],
                "dependency_count": r["dependency_count"],
                "dag_depth": r["dag_depth"], "max_layer_width": r["max_layer_width"],
                "max_in_degree": r["max_in_degree"], "max_out_degree": r["max_out_degree"],
                "mean_in_degree": round(r["mean_in_degree"], 3), "mean_out_degree": round(r["mean_out_degree"], 3),
                "root_count": r["root_count"], "leaf_count": r["leaf_count"],
                "duration_mean_s": round(r["duration_seconds"]["mean"], 3) if r["duration_seconds"]["mean"] is not None else None,
                "duration_median_s": r["duration_seconds"]["median"],
                "duration_stdev_s": round(r["duration_seconds"]["stdev"], 3),
                "payload_mean_bytes": round(r["dependency_payload_bytes"]["mean"], 1) if r["dependency_payload_bytes"]["mean"] is not None else None,
                "payload_total_bytes": r["dependency_payload_bytes"]["total"],
                "recorded_makespan_seconds": r["recorded_makespan_seconds"],
                "every_task_fits_largest_node": r["resource_feasibility_vs_reference_cluster"]["every_task_fits_largest_node"],
                "source_sha256": r["source_sha256"],
            })

    print(f"Validated {len(reports)} datasets ({sum(1 for r in reports if r.get('importer_compatible'))} importer-compatible).")
    print(f"Report: {OUTPUT_JSON}")
    print(f"Stats CSV: {OUTPUT_CSV}")
    for r in reports:
        if r.get("importer_compatible"):
            print(f"  OK   {r['label']:55s} tasks={r['imported_task_count']:5d} depth={r['dag_depth']:3d} "
                  f"width={r['max_layer_width']:4d} maxindeg={r['max_in_degree']:5d} maxoutdeg={r['max_out_degree']:5d}")
        else:
            print(f"  FAIL {r['label']:55s} {r.get('importer_error')}")


if __name__ == "__main__":
    main()
