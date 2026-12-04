"""Freeze development-selected models and audit held-out data without scheduling."""

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

from Envs.edge_cloud_simulator import EdgeCloudSimulator
from Envs.wfcommons_importer import ResourceProfile, import_montage_workflow
from Envs.workflow_extractor import extract_connected_subgraph
from edge_cloud_experiment import load_config
from rl import features
from rl.actor_critic import HIDDEN_DIM
from rl.phase10_validation import canonical_fingerprint, sha256_file
from rl.ppo_agent import PPOAgent
from run_phase10_ablations import _rank


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = Path("results") / "phase10_ablations" / "campaign_20261204T130620149819Z_462faf24"
ACQUISITION = Path("datasets") / "pegasus" / "additional" / "acquisition_manifest.json"
HELDOUT = Path("datasets") / "pegasus" / "held_out_test" / "held_out_test_manifest.json"
SEEDS = (1234, 2345, 3456)
CONFIGURATIONS = {
    "A_generous": "configs/edge_cloud_pegasus.json",
    "B_intermediate": "configs/edge_cloud_pegasus_b_intermediate.json",
    "C_constrained": "configs/edge_cloud_pegasus_c_constrained.json",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_record(path, root=ROOT):
    path = Path(path)
    if not path.is_absolute():
        path = root / path
    return {"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}


def verify_files(records, root=ROOT):
    for record in records:
        require(sha256_file(root / record["path"]) == record["sha256"],
                f"Frozen input hash mismatch: {record['path']}")


def parameter_hash(agent):
    digest = hashlib.sha256()
    for name, value in sorted(agent.network.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str((str(tensor.dtype), list(tensor.shape))).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def freeze_models(root=ROOT, campaign=CAMPAIGN):
    records = []
    for seed in SEEDS:
        directories = list((root / campaign / "C_decay").glob(f"seed_{seed}_*"))
        require(len(directories) == 1, f"Expected exactly one C_decay run for seed {seed}")
        directory = directories[0]
        log = sorted(read(directory / "validation_log.json"), key=lambda row: row["after_episode"])
        require(len(log) == 40 and [row["after_episode"] for row in log] == list(range(25, 1001, 25)),
                "Incomplete development-validation schedule")
        selected = max(log, key=lambda row: _rank(row["per_case"]))
        summary = read(directory / "run_summary.json")
        require(summary["best_checkpoint_episode"] == selected["after_episode"],
                "Stored best checkpoint does not match development ranking")
        metadata = read(directory / "pre_execution_metadata.json")
        effective = read(directory / "effective_configuration.json")
        require(summary["experiment"] == "C_decay" and summary["seed"] == seed,
                "Wrong final training protocol or seed")
        for name in ("rl/features.py", "rl/actor_critic.py", "rl/ppo_agent.py",
                     "rl/baselines.py", "Envs/edge_cloud_rl_env.py", "Envs/edge_cloud_simulator.py"):
            if name in metadata["source_sha256"]:
                require(sha256_file(root / name) == metadata["source_sha256"][name],
                        f"Inference implementation differs from training: {name}")
        checkpoint = directory / "best.pt"
        agent = PPOAgent.load(str(checkpoint), seed=seed)
        require(all(bool(torch.isfinite(value).all()) for value in agent.network.state_dict().values()),
                "Non-finite model parameters")
        records.append({
            "seed": seed, "selected_episode": selected["after_episode"],
            "development_validation": selected["summary"],
            "checkpoint": file_record(checkpoint, root),
            "parameter_sha256": parameter_hash(agent),
            "training_source_commit": metadata["git_commit"],
            "training_source_sha256": metadata["source_sha256"],
            "training_configuration_sha256": metadata["configuration_sha256"],
            "effective_configuration": effective,
            "evidence": [file_record(directory / name, root) for name in (
                "validation_log.json", "run_summary.json", "pre_execution_metadata.json",
                "effective_configuration.json", "training_workloads.json",
            )],
            "architecture": {
                "name": "ActorCritic", "hidden_dim": HIDDEN_DIM, "activation": "ReLU",
                "candidate_feature_dim": agent.network.feature_dim,
                "global_feature_dim": agent.network.global_dim,
                "parameter_count": agent.network.parameter_count(),
                "actor": "shared pair MLP(26,64,64), Linear(64,1), deterministic first argmax",
                "critic": "mean candidate pooling, MLP(68,64,1)",
            },
        })
    return {
        "protocol": "C_decay", "selection_data": "fixed development validation only",
        "selection_rule": "maximum completed cases; minimum completed mean; earliest episode tie",
        "all_training_seeds": list(SEEDS), "last_checkpoint_sensitivity": False,
        "feature_normalization": {
            "implementation": file_record(Path("rl") / "features.py", root),
            "fit_on_held_out": False,
            "duration_reference": features._REF_DURATION,
            "payload_reference": features._REF_PAYLOAD,
            "time_reference": features._REF_TIME,
            "task_features": features.TASK_FEATURE_NAMES,
            "node_features": features.NODE_FEATURE_NAMES,
            "pair_features": features.PAIR_FEATURE_NAMES,
            "global_features": features.GLOBAL_FEATURE_NAMES,
            "note": "All scaling, capacity divisions and clipping remain exactly in hashed features.py.",
        },
        "models": records,
        "phase10c_analysis": file_record(
            Path("results") / "phase10c_analysis" / CAMPAIGN.name / "scientific_comparison.json", root
        ) if campaign == CAMPAIGN else None,
    }


def reconstruct(entry, source, root=ROOT):
    manifest_path = root / entry["manifest_path"]
    record = read(manifest_path)
    provenance = record["provenance"]
    source_path = root / source["local_path"]
    require(sha256_file(source_path) == source["sha256"] == provenance["source_dataset_sha256"]
            == entry["source_dataset_sha256"], "Source dataset hash mismatch")
    require(entry["source_url"] == source["source_url"], "Extraction source URL mismatch")
    require(record["source_family"] == entry["family"]
            and record["source_filename"] == entry["instance"], "Source identity mismatch")
    require(provenance["resource_assignment_seed"] == 7 and provenance["extraction_seed"] == 1,
            "Resource seed or extraction seed differs from the frozen historical protocol")
    imported = import_montage_workflow(
        source_path, resource_profile=ResourceProfile(**provenance["resource_profile"]),
        resource_seed=provenance["resource_assignment_seed"],
    )
    extracted = extract_connected_subgraph(
        imported, source_path, provenance["target_task_count"], provenance["extraction_seed"])
    require(json.loads(json.dumps(asdict(extracted.provenance))) == provenance,
            f"Extraction provenance mismatch: {manifest_path}")
    dependencies = [asdict(dep) for dep in extracted.dependencies]
    require(dependencies == record["dependencies"], f"Dependency/payload mismatch: {manifest_path}")
    require(len(extracted.tasks) == record["task_count"] == entry["actual_task_count"],
            "Actual task count mismatch")
    require(len(dependencies) == record["dependency_count"] == entry["preserved_edge_count"],
            "Preserved dependency count mismatch")
    require(provenance["dag_depth"] == entry["dag_depth"], "DAG depth mismatch")
    return extracted, record


def separation_fingerprints(root=ROOT):
    from rl.phase10_validation import build_original_workloads
    from rl.workload_provider import montage_dev_workload, training_curriculum
    from run_phase10_ablations import build_training_manifest
    from train_full_ppo import build_curriculum, build_validation_set

    fingerprints = set()
    evidence = []
    for seed in SEEDS:
        for _, tasks, deps in training_curriculum(seed):
            fingerprints.add(canonical_fingerprint(tasks, deps))
        for _, tasks, deps, _ in build_curriculum(seed):
            fingerprints.add(canonical_fingerprint(tasks, deps))
        for arm in ("A_control", "B_mixed", "C_decay"):
            matches = list((root / CAMPAIGN / arm).glob(f"seed_{seed}_*/training_workloads.json"))
            require(len(matches) == 1, "Missing Phase 10C training evidence")
            evidence.append(file_record(matches[0], root))
            fingerprints.update(row["workflow_fingerprint"] for row in read(matches[0]))
            _, generated = build_training_manifest(arm, seed, read(root / "configs/ppo_full_training.json"))
            require([row["workflow_fingerprint"] for row in generated] ==
                    [row["workflow_fingerprint"] for row in read(matches[0])],
                    "Training manifest differs from deterministic reconstruction")
    for _, tasks, deps in build_validation_set():
        fingerprints.add(canonical_fingerprint(tasks, deps))
    for item in build_original_workloads()[0]:
        fingerprints.add(item["fingerprint"])
    for size in (10, 20, 30, 40, 50):
        for seed in range(1, 6):
            tasks, deps = montage_dev_workload(size, seed)
            fingerprints.add(canonical_fingerprint(tasks, deps))
    return fingerprints, evidence


def audit_datasets(root=ROOT):
    acquisition, index = read(root / ACQUISITION), read(root / HELDOUT)
    require(len(acquisition["datasets"]) == 9, "Expected nine reserved source instances")
    require(Counter(row["family"] for row in acquisition["datasets"]) ==
            {"montage": 3, "epigenomics": 3, "1000genome": 3}, "Unexpected source families")
    sources = {(row["family"], row["filename"]): row for row in acquisition["datasets"]}
    require(len(sources) == 9 and len({row["sha256"] for row in sources.values()}) == 9,
            "Repeated original source instance")
    inputs = [file_record(path, root) for path in (
        ACQUISITION, HELDOUT, Path("configs/ppo_dataset_manifest.json"),
        Path("descriptionFiles/PHASE9_DATASET_PREPARATION_REPORT.md"),
        Path("datasets/pegasus/montage.json"),
    )]
    source_audit = []
    raw_sources = {}
    for key, source in sources.items():
        path = root / source["local_path"]
        require(sha256_file(path) == source["sha256"], "Acquired source hash mismatch")
        raw = read(path)
        require(path.stat().st_size == source["size_bytes"], "Acquired source size mismatch")
        require(str(raw["schemaVersion"]) == source["schema_version"] == "1.6",
                "Unexpected WfCommons schema")
        require(source["source_url"] ==
                f"https://raw.githubusercontent.com/wfcommons/WfInstances/main/pegasus/{key[0]}/{key[1]}",
                "Unexpected source URL")
        require(len(raw["workflow"]["specification"]["tasks"]) == source["specification_task_count"],
                "Source specification count mismatch")
        require(len(raw["workflow"]["execution"]["tasks"]) == source["execution_task_count"],
                "Source execution count mismatch")
        imported = import_montage_workflow(path, resource_seed=7)
        raw_sources[key] = raw
        inputs.append(file_record(path, root))
        source_audit.append({
            **source, "execution_identifier": raw.get("name"),
            "created_at": raw.get("createdAt"), "schema_import": "valid",
            "imported_tasks": len(imported.tasks), "provenance": asdict(imported.provenance),
        })
    used, training_evidence = separation_fingerprints(root)
    inputs.extend(training_evidence)
    configurations = {}
    for label, path in CONFIGURATIONS.items():
        nodes, _, _, links = load_config(root / path)
        configurations[label] = (nodes, links)
        inputs.append(file_record(Path(path), root))
    unique, aliases, sizes, skipped = {}, [], [], []
    selected_ids = defaultdict(list)
    feasible = []
    for entry in index["entries"]:
        key = (entry["family"], entry["instance"])
        source = sources[key]
        if entry["status"] != "extracted":
            require(entry["status"] == "skipped_insufficient_tasks"
                    and entry["target_size"] > source["specification_task_count"],
                    "Undocumented skipped extraction")
            skipped.append(entry)
            continue
        extracted, manifest = reconstruct(entry, source, root)
        fingerprint = canonical_fingerprint(extracted.tasks, extracted.dependencies)
        require(fingerprint not in used, "Held-out workload overlaps training/development")
        provenance = manifest["provenance"]
        require(provenance["resource_assignment_seed"] == 7 and provenance["extraction_seed"] == 1,
                "Unexpected extraction/resource seed")
        raw = raw_sources[key]
        spec = {row["id"]: row for row in raw["workflow"]["specification"]["tasks"]}
        execution = {row["id"]: row for row in raw["workflow"]["execution"]["tasks"]}
        file_sizes = {row["id"]: row["sizeInBytes"] for row in raw["workflow"]["specification"]["files"]}
        for task in extracted.tasks:
            require(task.duration == execution[task.task_id]["runtimeInSeconds"],
                    "Task duration not preserved from recorded runtime")
        for dep in extracted.dependencies:
            payload = sum(file_sizes[name] for name in
                          set(spec[dep.parent].get("outputFiles", [])) &
                          set(spec[dep.child].get("inputFiles", [])))
            require(dep.data_size == payload, "Payload not preserved from shared recorded files")
        for label, (nodes, links) in configurations.items():
            invalid = [task.task_id for task in extracted.tasks if not any(
                task.cpu <= node.cpu_capacity and task.memory <= node.memory_capacity
                and (not task.allowed_tiers or node.tier in task.allowed_tiers) for node in nodes)]
            require(not invalid, f"Statically infeasible workload: {entry['manifest_path']} / {label}")
            EdgeCloudSimulator(nodes, extracted.tasks, extracted.dependencies, links=links)
            feasible.append({"manifest_path": entry["manifest_path"], "configuration": label,
                             "statically_feasible": True})
        inputs.append(file_record(Path(entry["manifest_path"]), root))
        selected_ids[key].append((entry["target_size"], set(provenance["selected_task_ids"])))
        record = {
            **entry, "workload_id": f"{key[0]}/{Path(key[1]).stem}/target{entry['target_size']}",
            "fingerprint": fingerprint, "manifest_sha256": sha256_file(root / entry["manifest_path"]),
            "source_path": source["local_path"], "resource_profile": provenance["resource_profile"],
            "resource_assignment_seed": provenance["resource_assignment_seed"],
            "selected_task_ids": provenance["selected_task_ids"],
            "size_limitation": provenance["size_limitation"],
        }
        if entry["target_size"] != len(extracted.tasks):
            sizes.append({"workload_id": record["workload_id"], "target": entry["target_size"],
                          "actual": len(extracted.tasks), "reason": provenance["size_limitation"]})
        if fingerprint in unique:
            aliases.append({"kept": unique[fingerprint]["workload_id"], "removed": record["workload_id"],
                            "fingerprint": fingerprint})
        else:
            unique[fingerprint] = record
    overlaps = []
    for (family, instance), members in selected_ids.items():
        for position, (size_a, ids_a) in enumerate(members):
            for size_b, ids_b in members[position + 1:]:
                shared = len(ids_a & ids_b)
                if shared:
                    overlaps.append({"family": family, "instance": instance, "size_a": size_a,
                                     "size_b": size_b, "shared_task_count": shared,
                                     "fraction_of_smaller": shared / min(len(ids_a), len(ids_b))})
    require(overlaps == index["overlap_within_instance"], "Stored overlap report does not reproduce")
    return {
        "audit_only_no_scheduling": True, "source_execution_groups": source_audit,
        "index_entry_count": len(index["entries"]), "valid_extracted_entries": sum(len(v) for v in selected_ids.values()),
        "skipped": skipped, "duplicate_aliases": aliases, "unique_workload_count": len(unique),
        "workloads": list(unique.values()), "size_limitations": sizes,
        "actual_size_distribution": dict(Counter(str(row["actual_task_count"]) for row in unique.values())),
        "family_distribution": dict(Counter(row["family"] for row in unique.values())),
        "overlap_within_instance": overlaps, "static_feasibility": feasible,
        "training_development_overlap": 0, "training_development_fingerprints_checked": len(used),
        "input_files": list({row["path"]: row for row in inputs}.values()),
        "limitations": [
            "Nine source files are provenance groups, not 45 independent executions.",
            "Source URLs reference main, not an immutable upstream commit; local SHA-256 pins bytes.",
            "Some execution name strings repeat; group by source filename and SHA-256, never name alone.",
            "Unique 26-task 1000Genome subgraphs retained at actual size, not relabeled 30/40/50.",
            "Boundary inputs are available at time zero; boundary transfers are not simulated.",
            "Recorded runtimes/payloads, synthetic CPU/memory, fixed resource seed 7.",
        ],
    }
