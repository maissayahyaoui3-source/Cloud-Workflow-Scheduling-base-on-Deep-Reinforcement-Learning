"""Read-only scientific comparison of isolated Phase 10B run artifacts."""

import argparse
import json
import statistics
from pathlib import Path


HEURISTICS = (
    "fcfs", "sjf", "independent_fcfs_min_finish",
    "independent_sjf_min_finish", "joint_min_finish",
)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cases(rows):
    indexed = {(row["fingerprint"], float(row["delay"])): row for row in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError("Empty or duplicate validation workload-delay cases")
    return indexed


def _metrics(rows):
    _cases(rows)
    completed = [row["makespan"] for row in rows if row["completed"]]
    return {
        "cases": len(rows),
        "completed": len(completed),
        "completion_rate": len(completed) / len(rows),
        "truncation_rate": sum(row["truncated"] for row in rows) / len(rows),
        "mean_makespan_completed": statistics.mean(completed) if completed else None,
    }


def _rank(checkpoint):
    metrics = _metrics(checkpoint["per_case"])
    mean = metrics["mean_makespan_completed"]
    return metrics["completed"], -(mean if mean is not None else float("inf"))


def _paired(rows, reference):
    actual, baseline = _cases(rows), _cases(reference)
    if actual.keys() != baseline.keys():
        raise ValueError("Paired comparisons require identical workload-delay cases")
    pairs = [(row, baseline[key]) for key, row in actual.items()
             if row["completed"] and baseline[key]["completed"]]
    differences = [row["makespan"] - base["makespan"] for row, base in pairs]
    baseline_mean = statistics.mean(base["makespan"] for _, base in pairs) if pairs else None
    result = {
        "total_cases": len(rows),
        "paired_completed_cases": len(pairs),
        "mean_difference_seconds": statistics.mean(differences) if pairs else None,
        "improvement_percent": (
            -100 * statistics.mean(differences) / baseline_mean if baseline_mean else None
        ),
    }
    return result


def _subgroups(rows, reference):
    output = {}
    baseline = _cases(reference)
    for field in ("size", "topology", "delay", "source"):
        if not all(field in row for row in rows):
            continue
        output[field] = {}
        for value in sorted({str(row[field]) for row in rows}):
            selected = [row for row in rows if str(row[field]) == value]
            matched = [baseline[(row["fingerprint"], float(row["delay"]))] for row in selected]
            output[field][value] = _paired(selected, matched)
    return output


def analyze_runs(run_directories, expected_seeds=(1234, 2345, 3456)):
    loaded = []
    identities = set()
    validation_hash = None
    reference_baselines = None
    source_identity = None
    configuration_identity = None
    for directory in run_directories:
        directory = Path(directory)
        metadata = _read(directory / "pre_execution_metadata.json")
        summary = _read(directory / "run_summary.json")
        training = _read(directory / "training_log.json")
        validations = _read(directory / "validation_log.json")
        baselines = _read(directory / "baseline_validation.json")
        identity = (summary["experiment"], summary["seed"])
        if identity in identities:
            raise ValueError(f"Duplicate arm/seed: {identity}")
        identities.add(identity)
        current_hash = metadata["validation_manifest"]["sha256"]
        provenance = metadata.get("pre_campaign", metadata)
        current_source = provenance["source_sha256"]
        current_configuration = {
            key: value for key, value in provenance["configuration_sha256"].items()
            if key != "effective_configuration.json"
        }
        if validation_hash is None:
            validation_hash, reference_baselines = current_hash, baselines
            source_identity = current_source
            configuration_identity = current_configuration
        if current_hash != validation_hash or current_source != source_identity:
            raise ValueError("Runs use different validation manifests or source code")
        if current_configuration != configuration_identity:
            raise ValueError("Runs use different campaign configurations")
        if baselines != reference_baselines:
            raise ValueError("Runs use different baseline cases, conditions or scores")
        if not validations or not training:
            raise ValueError("Run has no training or validation records")
        validations = sorted(validations, key=lambda row: row["after_episode"])
        if len({row["after_episode"] for row in validations}) != len(validations):
            raise ValueError("Duplicate validation checkpoints")
        expected_cases = _cases(baselines[HEURISTICS[0]]["per_case"])
        for checkpoint in validations:
            if _cases(checkpoint["per_case"]).keys() != expected_cases.keys():
                raise ValueError("Validation checkpoint does not match fixed baseline grid")
        loaded.append((directory, summary, training, validations, baselines))
    if not loaded:
        raise ValueError("Select at least one run directory")

    strongest = max(HEURISTICS, key=lambda policy: (
        _metrics(reference_baselines[policy]["per_case"])["completed"],
        -(_metrics(reference_baselines[policy]["per_case"])["mean_makespan_completed"]
          if _metrics(reference_baselines[policy]["per_case"])["mean_makespan_completed"]
          is not None else float("inf")),
    ))
    reference = reference_baselines[strongest]["per_case"]
    per_run, final_cases = [], {}
    for directory, summary, training, validations, _ in loaded:
        best = max(validations, key=_rank)
        final = validations[-1]
        best_metrics, final_metrics = _metrics(best["per_case"]), _metrics(final["per_case"])
        late = {row["after_episode"]: row for row in validations
                if row["after_episode"] in range(800, 1001, 25)}
        sustained_complete = len(late) == 9 and all(
            _metrics(row["per_case"])["completion_rate"] == 1 for row in late.values()
        )
        median = statistics.median(
            _metrics(row["per_case"])["mean_makespan_completed"] for row in late.values()
        ) if sustained_complete else None
        best_mean = best_metrics["mean_makespan_completed"]
        final_mean = final_metrics["mean_makespan_completed"]
        comparable = best_metrics["completion_rate"] == final_metrics["completion_rate"] == 1
        transitions = sum(row["transitions"] for row in training)
        total_time = summary["wall_clock_seconds"]
        completed_episodes = sum(row["completion_rate"] == 1 for row in training)
        all_validation = [row for entry in validations for row in entry["per_case"]]
        full_schedule = set(range(25, 1001, 25)).issubset(
            {entry["after_episode"] for entry in validations}
        ) and len(training) == 1000
        result = {
            "directory": str(directory), "experiment": summary["experiment"],
            "seed": summary["seed"], "best_checkpoint_episode": best["after_episode"],
            "best": best_metrics, "final": final_metrics,
            "median_final_nine_mean_makespan": median,
            "final_nine_checkpoint_count": len(late),
            "full_prespecified_schedule": full_schedule,
            "best_to_final_degradation_seconds": final_mean - best_mean if comparable else None,
            "best_to_final_degradation_percent": (
                100 * (final_mean - best_mean) / best_mean
                if comparable and best_mean else None
            ),
            "paired_vs_strongest_heuristic": _paired(final["per_case"], reference),
            "subgroups_vs_strongest_heuristic": _subgroups(final["per_case"], reference),
            "training_completion_rate": completed_episodes / len(training),
            "training_truncation_rate": sum(row["truncated"] for row in training) / len(training),
            "validation_all_checkpoints": _metrics_with_repeated_cases(all_validation),
            "episodes": len(training), "environment_transitions": transitions,
            "ppo_updates": sum(row["ppo_update_performed"] for row in training),
            "wall_clock_seconds": total_time,
            "baseline_wall_clock_seconds": summary["baseline_wall_clock_seconds"],
            "training_and_validation_wall_clock_seconds":
                summary["training_and_validation_wall_clock_seconds"],
            "environment_transitions_per_total_second": transitions / total_time if total_time else None,
        }
        per_run.append(result)
        final_cases[(summary["experiment"], summary["seed"])] = final["per_case"]
    by_identity = {(row["experiment"], row["seed"]): row for row in per_run}
    cross_seed, paired_control = {}, {}
    for arm in sorted({row["experiment"] for row in per_run}):
        selected = [row for row in per_run if row["experiment"] == arm]
        values = [row["final"]["mean_makespan_completed"] for row in selected
                  if row["final"]["completion_rate"] == 1]
        cross_seed[arm] = {
            "seeds": sorted(row["seed"] for row in selected),
            "complete_seed_count": len(values),
            "mean_final_makespan": statistics.mean(values) if values else None,
            "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
            "range_seconds": [min(values), max(values)] if values else None,
        }
        if arm == "A_control":
            continue
        paired = []
        for row in selected:
            seed = row["seed"]
            control = by_identity.get(("A_control", seed))
            if control is None:
                continue
            comparison = _paired(final_cases[(arm, seed)], final_cases[("A_control", seed)])
            comparison["seed"] = seed
            comparison["sustained_improvement"] = (
                row["median_final_nine_mean_makespan"] < control["median_final_nine_mean_makespan"]
                if row["median_final_nine_mean_makespan"] is not None
                and control["median_final_nine_mean_makespan"] is not None else None
            )
            comparison["completion_not_worse"] = (
                row["final"]["completed"] >= control["final"]["completed"]
            )
            paired.append(comparison)
        full = (
            {row["seed"] for row in paired} == set(expected_seeds)
            and all(row["full_prespecified_schedule"] for row in per_run
                    if row["experiment"] in (arm, "A_control"))
            and all(row["paired_completed_cases"] == row["total_cases"] for row in paired)
        )
        improvements = [row["improvement_percent"] for row in paired
                        if row["improvement_percent"] is not None]
        mean = statistics.mean(improvements) if improvements else None
        paired_control[arm] = {
            "paired_seeds": paired, "sufficient_full_campaign_evidence": full,
            "mean_paired_seed_improvement_percent": mean,
            "screening_pass": (
                sum(row["improvement_percent"] > 0 for row in paired) >= 2 and mean >= 5
                if full else None
            ),
            "sustained_performance_pass": (
                sum(row["sustained_improvement"] is True for row in paired) >= 2
                and all(row["completion_not_worse"] for row in paired)
                if full else None
            ),
        }
    return {
        "validation_manifest_sha256": validation_hash,
        "strongest_heuristic": strongest, "runs": per_run,
        "cross_seed_variability": cross_seed, "paired_vs_A_control": paired_control,
        "interpretation": "Descriptive development-only results; no forgetting or convergence claim.",
    }


def _metrics_with_repeated_cases(rows):
    return {
        "cases_across_checkpoints": len(rows),
        "completion_rate": sum(row["completed"] for row in rows) / len(rows),
        "truncation_rate": sum(row["truncated"] for row in rows) / len(rows),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze_runs(args.runs)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
    print(f"Analyzed {len(result['runs'])} runs: {args.output}")


if __name__ == "__main__":
    main()
