"""Canonical workload and manifest helpers for Phase 10B development validation."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

from rl.workload_provider import montage_dev_workload, synthetic_layered_dag


ROOT = Path(__file__).resolve().parents[1]
SOURCE_MANIFEST = ROOT / "configs" / "phase10_validation.json"
CORRECTED_MANIFEST = ROOT / "configs" / "phase10_validation_corrected.json"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_fingerprint(tasks, dependencies):
    task_repr = sorted(
        (task.task_id, round(task.duration, 6), round(task.cpu, 6), round(task.memory, 6))
        for task in tasks
    )
    dep_repr = sorted(
        (dep.parent, dep.child, round(dep.data_size, 3)) for dep in dependencies
    )
    payload = json.dumps({"tasks": task_repr, "deps": dep_repr}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_original_workloads(config_path=SOURCE_MANIFEST):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    sizes = config["synthetic"]["sizes"]
    seeds = config["synthetic"]["seeds"]
    topologies = config["synthetic"]["topologies"]
    workloads = []
    for size in sizes:
        for topology, definition in topologies.items():
            width = 5 if topology == "narrow" else max(5, size // 2)
            for seed in seeds:
                tasks, deps = synthetic_layered_dag(size, seed, max_layer_width=width)
                workloads.append({
                    "workload": f"synthetic-{topology}-{size}-{seed}",
                    "source": "synthetic",
                    "topology": topology,
                    "size": size,
                    "generator_seed": seed,
                    "max_layer_width": width,
                    "generator_definition": definition,
                    "fingerprint": canonical_fingerprint(tasks, deps),
                    "_tasks": tasks,
                    "_dependencies": deps,
                })
        extraction_seed = config["montage_dev"]["extraction_seed"]
        tasks, deps = montage_dev_workload(size, extraction_seed)
        workloads.append({
            "workload": f"montage-dev-{size}-{extraction_seed}",
            "source": "montage_dev",
            "topology": "trace",
            "size": size,
            "generator_seed": extraction_seed,
            "fingerprint": canonical_fingerprint(tasks, deps),
            "_tasks": tasks,
            "_dependencies": deps,
        })
    return workloads, config


def build_corrected_manifest(config_path=SOURCE_MANIFEST):
    workloads, config = build_original_workloads(config_path)
    grouped = defaultdict(list)
    for workload in workloads:
        grouped[workload["fingerprint"]].append(workload)
    duplicates = [
        {
            "fingerprint": fingerprint,
            "workloads": [item["workload"] for item in members],
        }
        for fingerprint, members in sorted(grouped.items())
        if len(members) > 1
    ]
    unique = []
    seen = set()
    for workload in workloads:
        if workload["fingerprint"] in seen:
            continue
        seen.add(workload["fingerprint"])
        unique.append({key: value for key, value in workload.items()
                       if not key.startswith("_")})

    delays = config["observation_delays_seconds"]
    original_cases = len(workloads) * len(delays)
    unique_cases = len(unique) * len(delays)
    distribution = {}
    for label, entries in (("original", workloads), ("unique", unique)):
        by_size = defaultdict(int)
        by_topology = defaultdict(int)
        for item in entries:
            by_size[str(item["size"])] += 1
            by_topology[item["topology"]] += 1
        distribution[label] = {
            "workflows_by_size": dict(sorted(by_size.items(), key=lambda pair: int(pair[0]))),
            "workflows_by_topology": dict(sorted(by_topology.items())),
            "cases_by_size": {
                key: value * len(delays)
                for key, value in sorted(by_size.items(), key=lambda pair: int(pair[0]))
            },
            "cases_by_topology": {
                key: value * len(delays) for key, value in sorted(by_topology.items())
            },
        }

    data_path = ROOT / "datasets" / "pegasus" / "montage.json"
    provider_path = ROOT / "rl" / "workload_provider.py"
    return {
        "name": "phase10_development_validation_corrected_v1",
        "status": "development only; not a final test",
        "correction": "Deduplicate by canonical structural+numeric workflow SHA-256 fingerprint; retain first source row.",
        "source_manifest": {
            "path": str(Path(config_path).relative_to(ROOT)),
            "sha256": sha256_file(config_path),
        },
        "original_workload_count": len(workloads),
        "duplicate_groups": duplicates,
        "removed_duplicate_workloads": len(workloads) - len(unique),
        "original_case_count": original_cases,
        "removed_duplicate_cases": original_cases - unique_cases,
        "unique_workload_count": len(unique),
        "unique_case_count": unique_cases,
        "observation_delays_seconds": delays,
        "resource_configuration": config["resource_configuration"],
        "evaluation": config["evaluation"],
        "separation": config["separation"],
        "distribution": distribution,
        "workloads": unique,
        "provenance": {
            "workflow_generator": "rl.workload_provider.synthetic_layered_dag",
            "workflow_generator_sha256": sha256_file(provider_path),
            "montage_dev_source": "datasets/pegasus/montage.json",
            "montage_dev_source_sha256": sha256_file(data_path),
            "montage_dev_extraction_seed": config["montage_dev"]["extraction_seed"],
        },
    }


def load_corrected_workloads(manifest_path=CORRECTED_MANIFEST):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    generated, _ = build_original_workloads()
    by_name = {item["workload"]: item for item in generated}
    loaded = []
    for record in manifest["workloads"]:
        original = by_name.get(record["workload"])
        if original is None:
            raise ValueError(f"Unknown workload in corrected manifest: {record['workload']}")
        if original["fingerprint"] != record["fingerprint"]:
            raise ValueError(f"Fingerprint mismatch for {record['workload']}")
        loaded.append((
            record["workload"], record["source"], record["topology"],
            record["size"], record["generator_seed"],
            original["_tasks"], original["_dependencies"], record["fingerprint"],
        ))
    fingerprints = [item[-1] for item in loaded]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Corrected validation manifest contains duplicate fingerprints")
    if len(loaded) != manifest["unique_workload_count"]:
        raise ValueError("Corrected validation workload count does not match manifest")
    return loaded, manifest
