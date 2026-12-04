"""Create the corrected development grid and reassess historical checkpoints.

This script reads synthetic and Montage development workloads only. It never
opens held-out candidate manifests or extracted held-out workflows.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.ppo_agent import PPOAgent
from rl.phase10_validation import (
    CORRECTED_MANIFEST,
    build_corrected_manifest,
    load_corrected_workloads,
)
from rl.workload_provider import reference_nodes
from run_phase10_ablations import (
    _baseline_validation,
    _evaluate_policy,
    _ppo_action,
    _summary,
)


OUTPUT_ROOT = Path("results/phase10_validation_corrected_reassessment")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=CORRECTED_MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    if args.manifest.exists():
        raise FileExistsError(f"Refusing to overwrite corrected manifest: {args.manifest}")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite reassessment output: {args.output}")

    manifest = build_corrected_manifest()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    workloads, loaded_manifest = load_corrected_workloads(args.manifest)
    nodes, links = reference_nodes()
    env = EdgeCloudSchedulingEnv(
        observation_mode="observed_only_admission", max_decisions=5000
    )
    delays = loaded_manifest["observation_delays_seconds"]
    baseline_data = _baseline_validation(env, nodes, links, workloads, delays)
    result_rows = []
    summary = {}
    for policy, record in baseline_data.items():
        result_rows.extend(record["per_case"])
        summary[policy] = record["summary"]

    checkpoint_root = Path("results/ppo_training")
    for seed in (1234, 2345, 3456):
        for label in ("best", "last"):
            checkpoint = checkpoint_root / f"seed_{seed}" / "checkpoints" / f"{label}.pt"
            agent = PPOAgent.load(str(checkpoint))
            policy_name = f"ppo_{seed}_{label}"
            rows = _evaluate_policy(
                env, nodes, links, workloads, delays, _ppo_action(agent), policy_name
            )
            result_rows.extend(rows)
            summary[policy_name] = _summary(rows)

    args.output.mkdir(parents=True, exist_ok=False)
    csv_path = args.output / "corrected_per_case.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    heuristic_names = [
        "fcfs", "sjf", "independent_fcfs_min_finish",
        "independent_sjf_min_finish", "joint_min_finish",
    ]
    strongest = min(
        heuristic_names,
        key=lambda policy: summary[policy]["mean_makespan_completed"],
    )
    reference = {
        row["workload"] + "|" + str(row["delay"]): row
        for row in result_rows if row["policy"] == strongest
    }
    comparisons = {}
    for policy, policy_summary in summary.items():
        if not policy.startswith("ppo_"):
            continue
        paired = []
        for row in result_rows:
            if row["policy"] != policy:
                continue
            base = reference[row["workload"] + "|" + str(row["delay"])]
            if row["completed"] and base["completed"]:
                paired.append(row["makespan"] - base["makespan"])
        baseline_mean = summary[strongest]["mean_makespan_completed"]
        ppo_mean = policy_summary["mean_makespan_completed"]
        comparisons[policy] = {
            "strongest_heuristic": strongest,
            "paired_cases": len(paired),
            "mean_paired_difference_seconds": statistics.mean(paired) if paired else None,
            "improvement_percent_vs_strongest_heuristic": (
                100.0 * (baseline_mean - ppo_mean) / baseline_mean
                if ppo_mean is not None and baseline_mean else None
            ),
        }

    output_summary = {
        "validation_manifest": str(args.manifest),
        "validation_manifest_sha256": __import__("hashlib").sha256(
            args.manifest.read_bytes()
        ).hexdigest(),
        "workload_count": loaded_manifest["unique_workload_count"],
        "case_count": loaded_manifest["unique_case_count"],
        "policies": summary,
        "ppo_comparisons": comparisons,
        "cache_policy": (
            "No Phase 10 historical per-case scores were reused: the prior "
            "candidate generator consulted actual dynamic resources and is not "
            "equivalent under delayed observations."
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(output_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "manifest": str(args.manifest),
        "reassessment_output": str(args.output),
        "original_cases": manifest["original_case_count"],
        "duplicate_groups": manifest["duplicate_groups"],
        "removed_duplicate_workloads": manifest["removed_duplicate_workloads"],
        "removed_duplicate_cases": manifest["removed_duplicate_cases"],
        "unique_cases": manifest["unique_case_count"],
        "strongest_heuristic": strongest,
        "summary": summary,
        "ppo_comparisons": comparisons,
    }, indent=2))


if __name__ == "__main__":
    main()
