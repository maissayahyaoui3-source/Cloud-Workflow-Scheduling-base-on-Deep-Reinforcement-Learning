"""Phase 9, dataset-preparation Task 4 -- extraction of reproducible
connected sub-workflows (10/20/30/40/50 tasks, where feasible) from the 9
additional, independent WfCommons execution instances acquired by
``acquire_additional_wfcommons_datasets.py``.

Reuses the EXISTING, UNMODIFIED extraction strategy
(``Envs.workflow_extractor.extract_connected_subgraph``, Strategy B, already
used for the development Montage sub-workflows in Phase 3) -- no new
extraction algorithm is introduced.

Strict separation (Task 4):
  - These extractions are written under ``datasets/pegasus/held_out_test/``,
    a directory DISTINCT from the existing
    ``datasets/pegasus/workloads/`` (Montage development sub-workflows, used
    throughout Phases 4-8 and in ``rl.workload_provider.montage_dev_workload``).
  - They are reserved EXCLUSIVELY for final testing (Task 5 of the Phase 9
    PPO instructions: "Reserve the new real datasets exclusively for final
    testing"); nothing in this script runs PPO, selects a checkpoint, or
    tunes any hyperparameter.
  - A single fixed extraction seed (``EXTRACTION_SEED = 1``) is used per
    (instance, size) pair -- enough for one reproducible sub-workflow per
    size, as requested ("extract reproducible connected sub-workflows of 10,
    20, 30, 40 and 50 tasks"). Multiple sizes extracted from the SAME source
    instance are explicitly NOT treated as independent executions (Task 4:
    "do not treat multiple subgraphs of the same execution instance as
    independent real executions") -- the manifest records, for every
    instance, which selected-task-ID sets overlap across sizes.
  - When an instance has fewer tasks than a requested size (e.g. the 41-task
    Epigenomics 1seq-100k instance cannot yield a 50-task sub-workflow), that
    size is skipped and the omission is recorded explicitly, never padded or
    faked ("where feasible").

Produces:
  - ``datasets/pegasus/held_out_test/<family>/<instance_slug>/<size>/seed1.json``
    (same manifest schema as the existing
    ``generate_montage_pilot_workloads.py`` output, for reuse by
    ``run_montage_pilot_experiments.reconstruct_workload``-style loaders);
  - ``datasets/pegasus/held_out_test/held_out_test_manifest.json`` (full
    provenance index + overlap report);
  - ``datasets/pegasus/held_out_test/held_out_test_summary.csv``.
"""

import csv
import json
from dataclasses import asdict
from pathlib import Path

from Envs.wfcommons_importer import import_montage_workflow
from Envs.workflow_extractor import (
    ExtractedWorkflow,
    compute_source_hash,
    extract_connected_subgraph,
)

ACQUISITION_MANIFEST = Path("datasets/pegasus/additional/acquisition_manifest.json")
OUTPUT_ROOT = Path("datasets/pegasus/held_out_test")
TARGET_SIZES = (10, 20, 30, 40, 50)
EXTRACTION_SEED = 1
RESOURCE_SEED = 7  # same convention as generate_montage_pilot_workloads.py


def _manifest_dict(extracted: ExtractedWorkflow, source_family: str, source_filename: str) -> dict:
    provenance = asdict(extracted.provenance)
    provenance["resource_profile"] = asdict(extracted.provenance.resource_profile)
    provenance["boundary_dependencies"] = [asdict(b) for b in extracted.provenance.boundary_dependencies]
    return {
        "note": (
            "HELD-OUT TEST sub-workflow, extracted from an independent real "
            "Pegasus/WfCommons execution instance NOT used during PPO "
            "training or validation (Phase 9 dataset-preparation Task 4). "
            "This is one connected induced subgraph of ONE real execution "
            "trace, not an independent Pegasus execution itself. Task "
            "durations and dependency payloads are MEASURED (from the "
            "original trace); CPU/memory requirements are SYNTHETIC (see "
            "resource_profile), assigned with the same mechanism already "
            "used for the existing Montage development workloads."
        ),
        "source_family": source_family,
        "source_filename": source_filename,
        "provenance": provenance,
        "task_count": len(extracted.tasks),
        "dependency_count": len(extracted.dependencies),
        "dependencies": [
            {"parent": d.parent, "child": d.child, "data_size": d.data_size} for d in extracted.dependencies
        ],
    }


def _slug(filename: str) -> str:
    return filename.replace(".json", "")


def main():
    acquisition = json.loads(ACQUISITION_MANIFEST.read_text(encoding="utf-8"))

    index = []
    summary_rows = []
    overlap_report = []

    for entry in acquisition["datasets"]:
        family = entry["family"]
        filename = entry["filename"]
        dataset_path = Path(entry["local_path"])
        slug = _slug(filename)
        print(f"\n=== {family}/{filename} (task_count={entry['specification_task_count']}) ===")

        imported = import_montage_workflow(dataset_path, resource_seed=RESOURCE_SEED)
        source_hash = compute_source_hash(dataset_path)
        available = len(imported.tasks)

        extracted_by_size = {}
        for size in TARGET_SIZES:
            if size > available:
                print(f"  size {size}: SKIPPED (instance only has {available} importable tasks after filtering)")
                index.append({
                    "family": family, "instance": filename, "target_size": size,
                    "status": "skipped_insufficient_tasks", "available_tasks": available,
                })
                continue
            extracted = extract_connected_subgraph(imported, dataset_path, size, EXTRACTION_SEED)
            extracted_by_size[size] = extracted
            manifest_path = OUTPUT_ROOT / family / slug / str(size) / f"seed{EXTRACTION_SEED}.json"
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(_manifest_dict(extracted, family, filename), indent=2), encoding="utf-8"
            )
            provenance = extracted.provenance
            print(f"  size {size}: actual={provenance.actual_task_count} edges={provenance.preserved_edge_count} "
                  f"depth={provenance.dag_depth} -> {manifest_path}")
            index.append({
                "family": family, "instance": filename, "target_size": size,
                "status": "extracted", "manifest_path": str(manifest_path).replace("\\", "/"),
                "actual_task_count": provenance.actual_task_count,
                "preserved_edge_count": provenance.preserved_edge_count,
                "dag_depth": provenance.dag_depth,
                "boundary_dependencies": len(provenance.boundary_dependencies),
                "source_dataset_sha256": source_hash,
                "source_url": entry["source_url"],
            })
            summary_rows.append({
                "family": family, "instance": filename, "target_size": size,
                "actual_size": provenance.actual_task_count, "edges": provenance.preserved_edge_count,
                "depth": provenance.dag_depth, "roots": provenance.root_count, "leaves": provenance.leaf_count,
                "critical_path_seconds": provenance.weighted_critical_path_seconds,
                "boundary_dependencies": len(provenance.boundary_dependencies),
            })

        # Overlap detection across sizes of the SAME source instance (Task 4:
        # multiple subgraphs of one execution instance are not independent).
        sizes = sorted(extracted_by_size)
        for i in range(len(sizes)):
            for j in range(i + 1, len(sizes)):
                size_a, size_b = sizes[i], sizes[j]
                ids_a = set(extracted_by_size[size_a].provenance.selected_task_ids)
                ids_b = set(extracted_by_size[size_b].provenance.selected_task_ids)
                shared = ids_a & ids_b
                if shared:
                    overlap_report.append({
                        "family": family, "instance": filename,
                        "size_a": size_a, "size_b": size_b,
                        "shared_task_count": len(shared),
                        "fraction_of_smaller": len(shared) / min(len(ids_a), len(ids_b)),
                    })

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "held_out_test_manifest.json").write_text(json.dumps({
        "description": (
            "Index of held-out test sub-workflows extracted from independent "
            "real WfCommons execution instances (NOT used in PPO training or "
            "validation). See overlap_within_instance for documented "
            "dependence between sub-workflow sizes extracted from the SAME "
            "source instance -- these are NOT independent samples."
        ),
        "extraction_seed": EXTRACTION_SEED,
        "target_sizes": list(TARGET_SIZES),
        "entries": index,
        "overlap_within_instance": overlap_report,
    }, indent=2), encoding="utf-8")

    with (OUTPUT_ROOT / "held_out_test_summary.csv").open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["family", "instance", "target_size", "actual_size", "edges", "depth",
                      "roots", "leaves", "critical_path_seconds", "boundary_dependencies"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    extracted_count = sum(1 for e in index if e["status"] == "extracted")
    skipped_count = sum(1 for e in index if e["status"] != "extracted")
    print(f"\nExtracted {extracted_count} held-out sub-workflows, skipped {skipped_count} "
          f"(insufficient tasks in source instance).")
    print(f"Manifest: {OUTPUT_ROOT / 'held_out_test_manifest.json'}")
    print(f"Summary CSV: {OUTPUT_ROOT / 'held_out_test_summary.csv'}")
    if overlap_report:
        print(f"Documented {len(overlap_report)} within-instance size-pair overlaps (expected, not independent).")


if __name__ == "__main__":
    main()
