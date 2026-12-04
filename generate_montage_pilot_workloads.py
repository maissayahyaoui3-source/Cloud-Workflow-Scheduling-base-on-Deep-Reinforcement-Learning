import csv
import json
from dataclasses import asdict
from pathlib import Path

from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import (
    ExtractedWorkflow,
    extract_connected_subgraph,
    workflows_are_distinct,
)

DATASET_PATH = Path("datasets/pegasus/montage.json")
OUTPUT_ROOT = Path("datasets/pegasus/workloads")
SMALL_TARGET_SIZES = (10, 20, 30, 40, 50)
SMALL_TARGET_SEEDS = (1, 2, 3, 4, 5)
LARGE_TARGET_SIZES = (100, 500, 1000)
LARGE_TARGET_SEED = 1
RESOURCE_SEED = 7


def _manifest_dict(extracted: ExtractedWorkflow) -> dict:
    provenance = asdict(extracted.provenance)
    provenance["resource_profile"] = asdict(extracted.provenance.resource_profile)
    provenance["boundary_dependencies"] = [
        asdict(b) for b in extracted.provenance.boundary_dependencies
    ]
    return {
        "note": (
            "Derived Montage sub-workflow extracted from one real Pegasus "
            "execution trace. Not an independent Pegasus execution instance. "
            "CPU/memory requirements are synthetic (see resource_profile). "
            "Task durations and dependency payloads are measured/derived "
            "from the original trace."
        ),
        "provenance": provenance,
        "task_count": len(extracted.tasks),
        "dependency_count": len(extracted.dependencies),
        "dependencies": [
            {"parent": d.parent, "child": d.child, "data_size": d.data_size}
            for d in extracted.dependencies
        ],
    }


def _write_manifest(extracted: ExtractedWorkflow, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_manifest_dict(extracted), indent=2), encoding="utf-8")


def main():
    imported = import_montage_workflow(DATASET_PATH, resource_seed=RESOURCE_SEED)
    print(
        f"Imported Montage workflow: {len(imported.tasks)} tasks, "
        f"{len(imported.dependencies)} dependencies "
        f"({imported.provenance.excluded_task_count} isolated zero-runtime tasks excluded)."
    )

    summary_rows = []
    all_extracted = {}

    for size in SMALL_TARGET_SIZES:
        generated = []
        for seed in SMALL_TARGET_SEEDS:
            extracted = extract_connected_subgraph(imported, DATASET_PATH, size, seed)
            workflow_id = f"montage-sub-{size}-seed{seed}"
            manifest_path = OUTPUT_ROOT / str(size) / f"seed{seed}.json"
            _write_manifest(extracted, manifest_path)
            all_extracted[workflow_id] = extracted
            generated.append((workflow_id, extracted))
            summary_rows.append(_summary_row(workflow_id, extracted))

        # Distinctness check across the 5 seeds for this target size.
        for i in range(len(generated)):
            for j in range(i + 1, len(generated)):
                id_a, wf_a = generated[i]
                id_b, wf_b = generated[j]
                if not workflows_are_distinct(wf_a, wf_b):
                    print(f"WARNING: {id_a} and {id_b} are NOT distinct")

    for size in LARGE_TARGET_SIZES:
        extracted = extract_connected_subgraph(imported, DATASET_PATH, size, LARGE_TARGET_SEED)
        workflow_id = f"montage-sub-{size}-seed{LARGE_TARGET_SEED}"
        manifest_path = OUTPUT_ROOT / str(size) / f"seed{LARGE_TARGET_SEED}.json"
        _write_manifest(extracted, manifest_path)
        all_extracted[workflow_id] = extracted
        summary_rows.append(_summary_row(workflow_id, extracted))

    # Full filtered Montage workflow: not an extraction, the complete imported graph.
    from Envs.workflow_extractor import _finalize  # internal reuse, no new model

    all_ids = sorted(task.task_id for task in imported.tasks)
    full_extracted = _finalize(
        imported, DATASET_PATH, all_ids, "full_filtered_workflow", None, None, None
    )
    workflow_id = "montage-full-filtered-4729"
    _write_manifest(full_extracted, OUTPUT_ROOT / "full" / "montage-full-filtered.json")
    all_extracted[workflow_id] = full_extracted
    summary_rows.append(_summary_row(workflow_id, full_extracted))

    summary_path = OUTPUT_ROOT / "pilot_summary.csv"
    fieldnames = [
        "workflow_id", "target_size", "actual_size", "edges", "roots", "leaves",
        "depth", "components", "critical_path_seconds", "total_runtime_seconds",
        "total_payload_bytes", "boundary_dependencies",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nWrote {len(summary_rows)} workload manifests under {OUTPUT_ROOT}")
    print(f"Summary table: {summary_path}\n")
    print(
        f"{'workflow_id':30s} {'target':>7s} {'actual':>7s} {'edges':>7s} "
        f"{'roots':>6s} {'leaves':>6s} {'depth':>6s} {'comp':>5s} "
        f"{'crit_path':>10s} {'boundary':>9s}"
    )
    for row in summary_rows:
        print(
            f"{row['workflow_id']:30s} {str(row['target_size']):>7s} "
            f"{row['actual_size']:>7d} {row['edges']:>7d} {row['roots']:>6d} "
            f"{row['leaves']:>6d} {row['depth']:>6d} {row['components']:>5d} "
            f"{row['critical_path_seconds']:>10.2f} {row['boundary_dependencies']:>9d}"
        )


def _summary_row(workflow_id, extracted):
    provenance = extracted.provenance
    return {
        "workflow_id": workflow_id,
        "target_size": provenance.target_task_count,
        "actual_size": provenance.actual_task_count,
        "edges": provenance.preserved_edge_count,
        "roots": provenance.root_count,
        "leaves": provenance.leaf_count,
        "depth": provenance.dag_depth,
        "components": provenance.connected_components,
        "critical_path_seconds": provenance.weighted_critical_path_seconds,
        "total_runtime_seconds": provenance.total_reference_runtime_seconds,
        "total_payload_bytes": provenance.total_dependency_payload_bytes,
        "boundary_dependencies": len(provenance.boundary_dependencies),
    }


if __name__ == "__main__":
    main()
