"""Reproduce Phase 10D descriptive analysis; never performs scheduling or training."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


APPROVED = "c0a145c0ef3f6c2e8372f64b271de997cf72d9e3a028d4e379cb82d3f1833a6c"
GATE = Path("results") / "phase10_heldout_gate" / "20261204T153948128246Z_d7ea140a"
BASELINES = ["fcfs", "sjf", "independent_fcfs_min_finish",
             "independent_sjf_min_finish", "joint_min_finish", "random_feasible"]
PPOS = [f"ppo_C_decay_seed_{s}" for s in (1234, 2345, 3456)]
POLICIES = BASELINES + PPOS
REFERENCE = "independent_fcfs_min_finish"
LABELS = dict(zip(POLICIES, ["FCFS", "SJF", "FCFS + Min-Finish", "SJF + Min-Finish",
                           "Joint Min-Finish", "Random feasible", "PPO 1234", "PPO 2345", "PPO 3456"]))
DIMENSIONS = ["family", "source_instance", "task_count", "resource_configuration", "observation_delay"]
METRICS = ["mean_active_cpu_utilization", "mean_active_memory_utilization",
           "mean_native_cpu_utilization", "mean_native_memory_utilization", "edge_tasks", "cloud_tasks",
           "edge_task_fraction", "communication_delay", "transferred_bytes", "scheduling_decisions",
           "admission_attempts", "rejected_admissions", "observation_wait_time",
           "scheduling_computation_seconds", "mean_scheduling_decision_seconds", "simulation_wall_clock_seconds"]
SESSION = Path(r"C:\Users\myahyaoui\.copilot\session-state\6cfe351d-14da-473d-8aa4-c93e649208ac\files")
EXISTING_SEALS = []
EVIDENCE = None


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    names = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, names)
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    return statistics.mean(values) if values else None


def descriptives(values):
    if not values:
        return dict(n=0, mean=None, median=None, sample_sd=None, q25=None, q75=None, iqr=None)
    q25, q75 = np.quantile(values, [0.25, 0.75], method="linear")
    return dict(n=len(values), mean=mean(values), median=statistics.median(values),
                sample_sd=statistics.stdev(values) if len(values) > 1 else None,
                q25=float(q25), q75=float(q75), iqr=float(q75-q25))


def key(row):
    return row["workflow_fingerprint"], row["resource_configuration"], row["observation_delay"]


def groups(rows, field):
    output = defaultdict(list)
    for row in rows:
        output[row[field]].append(row)
    return output


def policy_summary(rows):
    completed = [row for row in rows if row["completed"]]
    stats = descriptives([row["makespan"] for row in completed])
    by_instance = groups(rows, "source_instance")
    source_means = [mean([r["makespan"] for r in rs if r["completed"]])
                    for rs in by_instance.values()]
    source_valid = [v for v in source_means if v is not None]
    result = {
        "attempted": len(rows), "completed": len(completed),
        "workflow_completion_fraction": len(completed)/len(rows),
        "task_completion_fraction": sum(r["completed_tasks"] for r in rows)/sum(r["task_count"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "failures": sum(r["failure_reason"] is not None for r in rows),
        **{f"makespan_{k}": v for k, v in stats.items()},
        "source_groups": len(by_instance),
        "source_macro_mean_makespan": mean(source_valid),
        "source_macro_mean_completion": mean([mean([float(r["completed"]) for r in rs])
                                              for rs in by_instance.values()]),
    }
    for metric in METRICS:
        result[f"{metric}_mean"] = mean([row[metric] for row in rows if row[metric] is not None])
    result["decision_weighted_ms"] = 1000*sum(r["scheduling_computation_seconds"] for r in rows)/sum(
        r["scheduling_decisions"] for r in rows)
    return result


def paired_summary(pairs):
    joint = [r for r in pairs if r["jointly_complete"]]
    finite_rel = [r["relative_improvement_pct"] for r in joint if r["relative_improvement_pct"] is not None]
    pvalues = [r["ppo_makespan"] for r in joint]
    bvalues = [r["baseline_makespan"] for r in joint]
    macro = []
    for subset in groups(joint, "source_instance").values():
        p = mean([r["ppo_makespan"] for r in subset])
        b = mean([r["baseline_makespan"] for r in subset])
        macro.append({"ppo": p, "baseline": b,
                      "aggregate": 100*(1-p/b) if b else None,
                      "relative": mean([r["relative_improvement_pct"] for r in subset
                                        if r["relative_improvement_pct"] is not None]),
                      "difference": mean([r["absolute_difference_seconds"] for r in subset])})
    mp, mb = mean(pvalues), mean(bvalues)
    return {
        "attempted_pairs": len(pairs), "jointly_complete_pairs": len(joint),
        "excluded_incomplete_pairs": len(pairs)-len(joint),
        "undefined_relative_pairs": len(joint)-len(finite_rel),
        "better": sum(r["absolute_difference_seconds"] < -1e-9 for r in joint),
        "equal": sum(abs(r["absolute_difference_seconds"]) <= 1e-9 for r in joint),
        "worse": sum(r["absolute_difference_seconds"] > 1e-9 for r in joint),
        "ppo_mean_seconds": mp, "baseline_mean_seconds": mb,
        "aggregate_relative_improvement_pct": 100*(1-mp/mb) if mb else None,
        "mean_case_relative_improvement_pct": mean(finite_rel),
        **{f"absolute_difference_{k}": v for k, v in
           descriptives([r["absolute_difference_seconds"] for r in joint]).items()},
        "source_groups": len(macro),
        "source_macro_ppo_mean_seconds": mean([r["ppo"] for r in macro]),
        "source_macro_baseline_mean_seconds": mean([r["baseline"] for r in macro]),
        "source_macro_ratio_of_means_improvement_pct": (
            100*(1-mean([r["ppo"] for r in macro])/mean([r["baseline"] for r in macro]))
            if macro and mean([r["baseline"] for r in macro]) else None),
        "source_macro_mean_instance_aggregate_improvement_pct": mean(
            [r["aggregate"] for r in macro if r["aggregate"] is not None]),
        "source_macro_mean_case_improvement_pct": mean(
            [r["relative"] for r in macro if r["relative"] is not None]),
        "source_macro_mean_absolute_difference_seconds": mean([r["difference"] for r in macro]),
    }


def fmt(value, digits=3):
    return "undefined" if value is None else f"{value:.{digits}f}"


def mdtable(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def verify(root, campaign):
    from rl.experiment_provenance import CampaignGuard
    from run_phase10_heldout_evaluation import load_protocol, case_seed, matrix_cases
    from rl.heldout_protocol import verify_files
    preflight = EVIDENCE["pre_execution"] if EVIDENCE else read(SESSION / "phase10d_final_preflight.json")
    protocol_path = root / GATE / "evaluation_protocol.json"
    assert sha(protocol_path) == APPROVED
    protocol, models, _ = load_protocol(protocol_path, include_heldout=True)
    manifest = read(root / protocol["heldout_manifest"]["path"])
    verify_files(manifest["source_inputs"])
    assert manifest["matrix"] == matrix_cases(manifest["workloads"])
    for name, digest in preflight["historical_results_sha256"].items():
        assert sha(root/name) == digest, f"Historical result modified: {name}"
    state = read(campaign/"campaign_state.json")
    metadata = read(campaign/"campaign_metadata.json")
    summary = read(campaign/"summary.json")
    assert state["stage"] == "completed" and not (campaign/"campaign_failure.json").exists()
    assert metadata["require_clean"] and metadata["pre_campaign"]["working_tree_clean"]
    assert metadata["pre_campaign"]["git_commit"] == preflight["commit"]
    ledger = state["output_sha256_before_state_write"]
    state_name = (campaign/"campaign_state.json").relative_to(root).as_posix()
    guard = CampaignGuard.__new__(CampaignGuard)
    guard.root, guard.output_root = root, campaign
    guard.initial = metadata["pre_campaign"]
    guard.initial_dirty_hashes = {}
    guard.outputs = {**ledger, state_name: sha(campaign/"campaign_state.json")}
    assert {p.relative_to(root).as_posix() for p in campaign.iterdir() if p.is_file()} == set(guard.outputs)
    campaign_output_count = len(guard.outputs)
    for seal in EXISTING_SEALS:
        sealed = read(seal)
        assert all(sha(root/name) == digest for name, digest in sealed.items())
        assert {p.relative_to(root).as_posix() for p in seal.parent.rglob("*") if p.is_file()} == (
            set(sealed) | {seal.relative_to(root).as_posix()})
        guard.outputs.update(sealed)
        guard.outputs[seal.relative_to(root).as_posix()] = sha(seal)
    current = guard.verify()
    raw = [read(p) for p in sorted(campaign.glob("case_*.json"))]
    assert len(raw) == summary["evaluations"] == 3078
    expected = {(r["fingerprint"], r["configuration"], r["observation_delay"], policy)
                for r in manifest["matrix"] for policy in POLICIES}
    assert len(expected) == len(raw) and {(*key(r), r["policy"]) for r in raw} == expected
    identity = {r["fingerprint"]: r for r in manifest["workloads"]}
    by_seed = {r["seed"]: r for r in models["models"]}
    missing, nonfinite = [], []
    required = ["family", "source_instance", "workload_id", "workflow_fingerprint", "task_count",
                "dag_depth", "resource_configuration", "observation_delay", "policy",
                "makespan", "completed_tasks", "completion_rate", "terminated", "truncated",
                "failure_reason", "mean_active_cpu_utilization", "mean_active_memory_utilization",
                "edge_tasks", "cloud_tasks", "communication_delay", "transferred_bytes",
                "scheduling_decisions", "admission_attempts", "rejected_admissions",
                "observation_wait_time", "scheduling_computation_seconds", "simulation_wall_clock_seconds"]
    for index, row in enumerate(raw, 1):
        workload = identity[row["workflow_fingerprint"]]
        assert row["source_instance"] == workload["instance"] and row["family"] == workload["family"]
        assert row["workload_id"] == workload["workload_id"]
        assert row["task_count"] == workload["actual_task_count"]
        assert row["observation_mode"] == "observed_only_admission"
        for field in required:
            if field not in row or (row[field] is None and field != "failure_reason"):
                missing.append({"case": index, "metric": field})
        for name, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                nonfinite.append({"case": index, "metric": name})
        if row["ppo_seed"] is not None:
            model = by_seed[row["ppo_seed"]]
            assert row["checkpoint_sha256"] == model["checkpoint"]["sha256"]
            assert row["parameter_sha256_before"] == row["parameter_sha256_after"] == model["parameter_sha256"]
        else:
            assert row["checkpoint_sha256"] is None
        if row["policy"] == "random_feasible":
            assert row["random_policy_seed"] == case_seed(*key(row))
        assert row["admission_attempts"] == row["admissions_accepted"]+row["rejected_admissions"]
        assert row["edge_tasks"]+row["cloud_tasks"] == len(row["placements"])
        if row["completed"]:
            assert row["completed_tasks"] == row["task_count"] == len(row["task_finish_times"])
            assert row["terminated"] and not row["truncated"] and row["failure_reason"] is None
            assert abs(max(row["task_finish_times"].values())-row["makespan"]) < 1e-7
        row["mean_native_cpu_utilization"] = mean([v["cpu"] for v in row["native_node_utilization"].values()])
        row["mean_native_memory_utilization"] = mean([v["memory"] for v in row["native_node_utilization"].values()])
        row["edge_task_fraction"] = row["edge_tasks"]/(row["edge_tasks"]+row["cloud_tasks"]) if row["placements"] else None
        # The RL auto-advance path never updates this simulator-run-only counter.
        row["raw_observation_wait_time"] = row["observation_wait_time"]
        row["observation_wait_time"] = None
        row["observation_wait_time_status"] = "unavailable: RL auto-advance does not instrument the simulator counter"
    assert not missing and not nonfinite
    assert summary["model_parameters_unchanged"]
    assert summary["completed"] == sum(r["completed"] for r in raw)
    assert summary["failures"] == sum(r["failure_reason"] is not None for r in raw)
    assert summary["truncated"] == sum(r["truncated"] for r in raw)
    return raw, protocol, models, manifest, {
        "assessment": "PARTIAL metric coverage; PASS campaign execution and integrity", "pre_execution": preflight,
        "execution_receipt": EVIDENCE["execution_receipt"] if EVIDENCE else read(SESSION/"phase10d_execution_receipt.json"),
        "regression_rerun": {"command": "python -B -m unittest discover -s tests",
                            "tests": 191, "passed": 191, "seconds": 94.024, "exit_code": 0},
        "campaign_directory": campaign.relative_to(root).as_posix(),
        "campaign_state_sha256": sha(campaign/"campaign_state.json"),
        "campaign_guard_verified": True, "authorized_output_files": campaign_output_count,
        "separately_sealed_prior_analysis_directories": [p.parent.relative_to(root).as_posix() for p in EXISTING_SEALS],
        "raw_results": len(raw), "unique_condition_policy_pairs": len(expected),
        "per_policy_evaluations": dict(Counter(r["policy"] for r in raw)),
        "missing_metrics": missing, "nonfinite_metrics": nonfinite,
        "semantically_unavailable_metrics": [{
            "metric": "observation_wait_time", "affected_evaluations": len(raw),
            "raw_recorded_value": 0.0, "analysis_value": None,
            "cause": "EdgeCloudSchedulingEnv._auto_advance_until_decidable_or_done calls sim._advance without updating sim._observation_wait_time; only EdgeCloudSimulator.run updates the counter",
            "source_evidence": ["Envs/edge_cloud_rl_env.py:164-188", "Envs/edge_cloud_rl_env.py:304-305",
                                "Envs/edge_cloud_simulator.py:338-345"],
            "interpretation": "Raw zeros are an uninstrumented counter, not measured absence of observation waiting. No simulation source change or campaign rerun.",
        }],
        "source_dataset_sha256_nulls": sum(r.get("source_dataset_sha256") is None for r in raw),
        "source_configuration_checkpoint_dataset_integrity": True,
        "historical_files_unchanged": len(preflight["historical_results_sha256"]),
        "initial_git_snapshot": metadata["pre_campaign"], "post_campaign_git_snapshot": current,
        "campaign_summary": summary,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def analyze(raw):
    summaries = [{"policy": policy, **policy_summary([r for r in raw if r["policy"] == policy])}
                 for policy in POLICIES]
    subgroups = []
    for dimension in DIMENSIONS:
        for value, subset in sorted(groups(raw, dimension).items()):
            for policy in POLICIES:
                subgroups.append({"dimension": dimension, "group": value, "policy": policy,
                                  **policy_summary([r for r in subset if r["policy"] == policy])})
    lookup = {(*key(r), r["policy"]): r for r in raw}
    pairs = []
    for row in raw:
        if row["policy"] not in PPOS:
            continue
        for baseline in BASELINES:
            b = lookup[(*key(row), baseline)]
            complete = row["completed"] and b["completed"]
            delta = row["makespan"]-b["makespan"] if complete else None
            pairs.append({**{k: row[k] for k in DIMENSIONS},
                          "workflow_fingerprint": row["workflow_fingerprint"], "workload_id": row["workload_id"],
                          "ppo_policy": row["policy"], "ppo_seed": row["ppo_seed"], "baseline": baseline,
                          "ppo_complete": row["completed"], "baseline_complete": b["completed"],
                          "jointly_complete": complete,
                          "ppo_makespan": row["makespan"] if complete else None,
                          "baseline_makespan": b["makespan"] if complete else None,
                          "absolute_difference_seconds": delta,
                          "relative_improvement_pct": 100*(1-row["makespan"]/b["makespan"])
                          if complete and b["makespan"] else None})
    paired = []
    for policy in PPOS:
        for baseline in BASELINES:
            paired.append({"ppo_policy": policy, "baseline": baseline, **paired_summary(
                [r for r in pairs if r["ppo_policy"] == policy and r["baseline"] == baseline])})
    paired_subgroups = []
    for dimension in DIMENSIONS:
        for value, subset in sorted(groups(pairs, dimension).items()):
            for policy in PPOS:
                for baseline in BASELINES:
                    paired_subgroups.append({"dimension": dimension, "group": value, "ppo_policy": policy,
                                             "baseline": baseline, **paired_summary(
                        [r for r in subset if r["ppo_policy"] == policy and r["baseline"] == baseline])})
    seed_means = [r["makespan_mean"] for r in summaries if r["policy"] in PPOS]
    seed_condition = []
    for case in sorted({key(r) for r in raw}):
        rows = [lookup[(*case, policy)] for policy in PPOS]
        values = [r["makespan"] for r in rows if r["completed"]]
        seed_condition.append({**{k: rows[0][k] for k in DIMENSIONS}, "workflow_fingerprint": case[0],
                               **descriptives(values), "complete_seeds": len(values)})
    collective = []
    for baseline in BASELINES:
        rs = [r for r in pairs if r["baseline"] == baseline]
        collective.append({"baseline": baseline, "interpretation": "Descriptive average across frozen seeds; not an ensemble policy",
                           **paired_summary(rs)})
    cross = {"seed_global_means": dict(zip(PPOS, seed_means)),
             "sample_sd_of_seed_global_means": statistics.stdev(seed_means),
             "range_of_seed_global_means": max(seed_means)-min(seed_means),
             "mean_case_interseed_sample_sd": mean([r["sample_sd"] for r in seed_condition if r["sample_sd"] is not None]),
             "max_case_interseed_sample_sd": max(r["sample_sd"] for r in seed_condition if r["sample_sd"] is not None),
             "seed_case_stats": seed_condition, "collective_paired": collective,
             "independence_warning": "Three seeds and nine source executions, not 3078 IID samples."}
    return summaries, subgroups, pairs, paired, paired_subgroups, cross


def figures(out, raw, summaries, subgroups, pairs, cross):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 120,
                         "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
    colors = dict(zip(POLICIES, plt.get_cmap("tab10").colors[:9]))
    directory = out/"figures"
    directory.mkdir()

    def save(fig, name):
        fig.savefig(directory/(name+".png"), dpi=300, bbox_inches="tight")
        fig.savefig(directory/(name+".pdf"), bbox_inches="tight")
        plt.close(fig)

    def grouped(dimension, title, filename, normalize=False):
        values = sorted({r[dimension] for r in raw})
        x = np.arange(len(values))
        fig, ax = plt.subplots(figsize=(11, 5))
        width = 0.09
        for index, policy in enumerate(POLICIES):
            heights = []
            for value in values:
                rs = [r for r in raw if r[dimension] == value and r["policy"] == policy and r["completed"]]
                if normalize:
                    refs = {key(r): r["makespan"] for r in raw
                            if r[dimension] == value and r["policy"] == REFERENCE and r["completed"]}
                    heights.append(mean([r["makespan"]/refs[key(r)] for r in rs if key(r) in refs and refs[key(r)]]))
                else:
                    heights.append(mean([r["makespan"] for r in rs]))
            ax.bar(x+(index-4)*width, heights, width, label=LABELS[policy], color=colors[policy])
        display = {"A_generous": "A: generous", "B_intermediate": "B: intermediate",
                   "C_constrained": "C: constrained", "1000genome": "1000Genome",
                   "montage": "Montage", "epigenomics": "Epigenomics"}
        ax.set_xticks(x, [display.get(v, str(v)) for v in values])
        ax.set_ylabel("Mean per-case makespan ratio (reference = 1)" if normalize else "Mean simulated makespan (s)")
        ax.set_xlabel({"task_count": "Actual task count", "family": "Workflow family",
                       "resource_configuration": "Infrastructure", "observation_delay": "Observation delay (s)"}[dimension])
        ax.set_title(title)
        if normalize:
            ax.axhline(1, color="black", linewidth=0.8, linestyle="--")
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
        ax.grid(axis="y", alpha=0.2)
        save(fig, filename)

    grouped("task_count", "Held-out performance at observed DAG sizes (no interpolation)", "01_makespan_by_actual_size")
    grouped("family", "Performance across scientific workflow families", "02_makespan_by_family")
    grouped("family", "Paired normalization to fixed FCFS + Min-Finish reference", "03_normalized_makespan", True)
    grouped("resource_configuration", "Sensitivity to infrastructure resource capacity", "04_resource_pressure")
    grouped("observation_delay", "Performance under naturally pessimistic delayed observations", "05_observation_delay")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, baseline in zip(axes.flat, BASELINES):
        data = [[r["relative_improvement_pct"] for r in pairs if r["baseline"] == baseline and
                 r["ppo_policy"] == policy and r["relative_improvement_pct"] is not None] for policy in PPOS]
        box = ax.boxplot(data, tick_labels=["1234", "2345", "3456"], patch_artist=True, showfliers=True)
        for patch, policy in zip(box["boxes"], PPOS):
            patch.set_facecolor(colors[policy])
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title("vs "+LABELS[baseline])
        ax.set_xlabel("PPO training seed")
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Per-case reduction (%)\nPositive favors PPO")
    axes[1, 0].set_ylabel("Per-case reduction (%)\nPositive favors PPO")
    fig.suptitle("Paired improvements: repeated conditions, not independent samples")
    fig.tight_layout()
    save(fig, "06_paired_improvement_distributions")
    instances = sorted({r["source_instance"] for r in raw})
    short = {v: f"{next(r['family'] for r in raw if r['source_instance']==v)}-{i+1}"
             for i, v in enumerate(instances)}
    fig, ax = plt.subplots(figsize=(12, 6))
    image = []
    for policy in POLICIES:
        image.append([mean([r["makespan"] for r in raw if r["source_instance"] == instance and
                           r["policy"] == policy and r["completed"]]) for instance in instances])
    im = ax.pcolormesh(np.asarray(image), shading="nearest", cmap="viridis", rasterized=False)
    ax.invert_yaxis()
    for i, row in enumerate(image):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if value < np.median(image) else "black", fontsize=8)
    ax.set_xticks(range(len(instances)), [short[i] for i in instances], rotation=30, ha="right")
    ax.set_yticks(range(9), [LABELS[p] for p in POLICIES])
    colorbar = fig.colorbar(im, ax=ax, label="Mean simulated makespan (s)")
    colorbar.solids.set_rasterized(False)
    ax.set_title("Nine original execution groups (identifier mapping in source_instance_key.csv)")
    save(fig, "07_source_instance_performance")
    csv_write(out/"source_instance_key.csv", [{"figure_label": short[i], "source_instance": i} for i in instances])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    values = [r["makespan_mean"] for r in summaries if r["policy"] in PPOS]
    axes[0].bar(["1234", "2345", "3456"], values, color=[colors[p] for p in PPOS])
    axes[0].set_ylabel("Pooled mean simulated makespan (s)")
    axes[0].set_xlabel("Frozen PPO seed")
    axes[0].set_title("Independent training seeds")
    family = sorted({r["family"] for r in raw})
    data = [[r["sample_sd"] for r in cross["seed_case_stats"] if r["family"] == f and r["sample_sd"] is not None] for f in family]
    axes[1].boxplot(data, tick_labels=family)
    axes[1].set_ylabel("Per-condition inter-seed sample SD (s)")
    axes[1].set_title("Variability across the same three seeds")
    fig.tight_layout()
    save(fig, "08_cross_seed_variability")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    resource_metrics = [
        ("mean_active_cpu_utilization_mean", "Active-node CPU utilization", 100, "%"),
        ("mean_native_cpu_utilization_mean", "All-node CPU utilization over makespan", 100, "%"),
        ("communication_delay_mean", "Accumulated dependency communication delay", 1, "s (not critical-path delay)"),
        ("transferred_bytes_mean", "Transferred dependency payload", 1e-6, "MB (decimal)"),
    ]
    for ax, (metric, title, scale, unit) in zip(axes.flat, resource_metrics):
        ax.bar(range(9), [r[metric]*scale for r in summaries], color=[colors[p] for p in POLICIES])
        ax.set_xticks(range(9), [LABELS[p] for p in POLICIES], rotation=45, ha="right", fontsize=8)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    save(fig, "09_utilization_and_communication")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title, unit in [
        (axes[0], "decision_weighted_ms", "Policy computation per scheduling decision", "ms / decision (log scale)"),
        (axes[1], "simulation_wall_clock_seconds_mean", "Real CPU evaluation time per case", "Wall-clock seconds (log scale)"),
    ]:
        ax.bar(range(9), [r[metric] for r in summaries], color=[colors[p] for p in POLICIES])
        ax.set_yscale("log")
        ax.set_xticks(range(9), [LABELS[p] for p in POLICIES], rotation=45, ha="right", fontsize=8)
        ax.set_ylabel(unit)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Measured software overhead on shared CPU; not simulated workflow time")
    fig.tight_layout()
    save(fig, "10_computational_overhead")


def report(out, raw, summaries, subgroups, paired, paired_subgroups, cross, integrity, models, protocol):
    stats = {r["policy"]: r for r in summaries}
    collective = {r["baseline"]: r for r in cross["collective_paired"]}
    reference = collective[REFERENCE]
    ppo_mean = mean([stats[p]["makespan_mean"] for p in PPOS])
    ppo_macro = mean([stats[p]["source_macro_mean_makespan"] for p in PPOS])
    ppo_ms = 1000*sum(r["scheduling_computation_seconds"] for r in raw if r["policy"] in PPOS)/sum(
        r["scheduling_decisions"] for r in raw if r["policy"] in PPOS)
    ref_ms = stats[REFERENCE]["decision_weighted_ms"]
    baseline_best = min(BASELINES, key=lambda p: stats[p]["makespan_mean"])
    family_results = []
    capacity_results = []
    delay_results = []
    for target, dimension in [(family_results, "family"), (capacity_results, "resource_configuration"),
                              (delay_results, "observation_delay")]:
        for value in sorted({r[dimension] for r in raw}):
            prs = [r for r in subgroups if r["dimension"] == dimension and r["group"] == value and r["policy"] in PPOS]
            br = next(r for r in subgroups if r["dimension"] == dimension and r["group"] == value and r["policy"] == REFERENCE)
            pm = mean([r["makespan_mean"] for r in prs])
            target.append((value, pm, br["makespan_mean"], 100*(1-pm/br["makespan_mean"])))
    negatives = sorted([r for r in paired_subgroups if r["baseline"] == REFERENCE and r["dimension"] == "source_instance"],
                       key=lambda r: r["aggregate_relative_improvement_pct"])
    ppo_resource = {m: mean([stats[p][m+"_mean"] for p in PPOS if stats[p][m+"_mean"] is not None])
                    for m in METRICS}
    resource_ref = stats[REFERENCE]
    summary = integrity["campaign_summary"]
    counts = Counter(r["task_count"] for r in raw if r["policy"] == "fcfs" and r["resource_configuration"] == "A_generous" and r["observation_delay"] == 0)
    failures = [r for r in raw if not r["completed"]]
    command = ("python -B run_phase10_heldout_evaluation.py --execute --protocol "
               r"results\phase10_heldout_gate\20261204T153948128246Z_d7ea140a\evaluation_protocol.json "
               "--approved-protocol-sha256 "+APPROVED)
    rq = {
        "RQ1": (
            "Non en moyenne face aux cinq heuristiques fixes : la moyenne des trois seeds est moins favorable "
            "à chacune ; les trois seeds battent en revanche Random feasible en moyenne. "
            f"La moyenne descriptive des trois seeds est {ppo_mean:.3f} s (macro source-instance {ppo_macro:.3f} s). "
            f"Face à la référence fixée {LABELS[REFERENCE]} ({stats[REFERENCE]['makespan_mean']:.3f} s), "
            f"la réduction du ratio des moyennes est {reference['aggregate_relative_improvement_pct']:.3f} %, "
            f"mais la moyenne des réductions par cas est {reference['mean_case_relative_improvement_pct']:.3f} %. "
            f"La baseline au plus faible makespan moyen observé est {LABELS[baseline_best]} "
            f"({stats[baseline_best]['makespan_mean']:.3f} s) ; ce constat ne change pas la référence prédéfinie."
        ),
        "RQ2": "Comparaisons PPO moyen / référence fixe par famille : " + "; ".join(
            f"{v}: {pm:.3f} / {bm:.3f} s, réduction agrégée {imp:.3f} %" for v, pm, bm, imp in family_results) +
            ". Les familles ne partagent pas nécessairement les mêmes tailles ni les mêmes runtimes ; pas d'effet causal isolé de la famille.",
        "RQ3": "Sensibilité aux capacités : " + "; ".join(
            f"{v}: PPO {pm:.3f} s, référence {bm:.3f} s, réduction {imp:.3f} %" for v, pm, bm, imp in capacity_results) +
            ". Les workflows et délais sont appariés ; les configurations modifient plusieurs capacités d'infrastructure ensemble.",
        "RQ4": "Sensibilité au délai : " + "; ".join(
            f"{v} s: PPO {pm:.3f} s, référence {bm:.3f} s, réduction {imp:.3f} %" for v, pm, bm, imp in delay_results) +
            f". Rejected admissions totales : {sum(r['rejected_admissions'] for r in raw)}. "
            "Des observations naturellement pessimistes ne testent pas une disponibilité optimiste ni une partial observability générale.",
        "RQ5": "La généralisation n'est pas uniforme entre seeds ; aucune ne bat la référence fixe en moyenne globale. "
        "Makespan moyen par seed : " + "; ".join(
            f"{p.rsplit('_', 1)[1]}: {stats[p]['makespan_mean']:.3f} s" for p in PPOS) +
            f". Sample SD des trois moyennes : {cross['sample_sd_of_seed_global_means']:.3f} s ; "
            f"moyenne des SD inter-seed par condition : {cross['mean_case_interseed_sample_sd']:.3f} s. "
            "La variabilité est observée, sans sélectionner la meilleure seed et sans démonstration de convergence.",
        "RQ6": (
            f"PPO moyen / référence : active CPU {100*ppo_resource['mean_active_cpu_utilization']:.3f} / "
            f"{100*resource_ref['mean_active_cpu_utilization_mean']:.3f} % ; active memory "
            f"{100*ppo_resource['mean_active_memory_utilization']:.3f} / "
            f"{100*resource_ref['mean_active_memory_utilization_mean']:.3f} % ; all-node CPU "
            f"{100*ppo_resource['mean_native_cpu_utilization']:.3f} / "
            f"{100*resource_ref['mean_native_cpu_utilization_mean']:.3f} %. "
            f"Edge fraction moyenne par cas {100*ppo_resource['edge_task_fraction']:.3f} / "
            f"{100*resource_ref['edge_task_fraction_mean']:.3f} % ; communication cumulée "
            f"{ppo_resource['communication_delay']:.3f} / {resource_ref['communication_delay_mean']:.3f} s ; "
            f"payload transféré {ppo_resource['transferred_bytes']/1e6:.3f} / "
            f"{resource_ref['transferred_bytes_mean']/1e6:.3f} MB. "
            "Une active utilization plus élevée peut refléter concentration et ne prouve pas une meilleure efficacité globale."
        ),
        "RQ7": (
            f"PPO : {ppo_ms:.4f} ms par décision (ratio somme temps / somme décisions), contre "
            f"{ref_ms:.4f} ms pour la référence, soit {ppo_ms/ref_ms:.2f}×. "
            "Le temps policy inclut feature construction et tensor conversion ; il exclut env.step/reset. "
            "L'ordre des policies est fixe, la machine est partagée ; pas de benchmark matériel contrôlé."
        ),
        "RQ8": (
            f"Face à la référence, {reference['worse']} comparaisons seed-condition sur "
            f"{reference['jointly_complete_pairs']} sont défavorables à PPO, {reference['equal']} égales et "
            f"{reference['better']} favorables. Plus mauvaise réduction agrégée source-instance/seed : "
            f"{negatives[0]['group']} / {negatives[0]['ppo_policy']} "
            f"({negatives[0]['aggregate_relative_improvement_pct']:.3f} %). "
            "Les CSV détaillés conservent aussi les cas défavorables face à chacune des six baselines."
        ),
    }
    rq["RQ4"] += (
        " Observation waiting time n'est pas mesuré correctement par le chemin RL : les zéros bruts proviennent "
        "d'un compteur non incrémenté. Ce champ est unavailable/null dans l'analyse ; aucun zéro interprété comme absence d'attente."
    )
    dump(out/"research_questions.json", rq)
    lines = [
        "# Phase 10D — Rapport scientifique final held-out", "",
        "## 1. Objectifs et périmètre", "",
        "Évaluer une seule fois la généralisation des trois checkpoints C_decay sélectionnés uniquement sur "
        "development-validation. Aucun training, tuning, nouvelle seed, changement de modèle, "
        "last-checkpoint sensitivity, GCN, MCTS ou D_combined n'a été exécuté. Chapter 4 reste inchangé.", "",
        "## 2. Sélection figée et protocole", "",
        f"Commit d'exécution : `{integrity['pre_execution']['commit']}`. "
        f"SHA-256 du protocole approuvé : `{APPROVED}`. Le contrôle strict du clean tree est intégré à `--execute`.", "",
        "Règle prédéfinie : maximum completion count, minimum mean development makespan, earliest checkpoint en cas d'égalité. "
        "Les trois seeds sont conservées sans sélection favorable après test.", "",
        mdtable(["Seed", "Épisode", "Development mean (s)", "Checkpoint SHA-256"], [
            [r["seed"], r["selected_episode"], fmt(r["development_validation"]["mean_makespan_completed"]), r["checkpoint"]["sha256"]]
            for r in models["models"]]), "",
        "Architecture ActorCritic et hyperparameters complets : manifest `final_model_selection.json` du gate. "
        "Pair MLP 26→64→64, actor 64→1, critic mean-pooling 68→64→1. "
        "Feature normalization fixe, aucune statistique apprise sur held-out. Inférence deterministic argmax, "
        "`eval()`, `inference_mode()` et gradients désactivés ; model parameter hashes vérifiés avant/après chaque cas.", "",
        "## 3. Provenance et diversité", "",
        "Neuf source executions WfCommons/Pegasus : trois Montage, trois Epigenomics et trois 1000Genome. "
        "45 entrées historiques ne sont pas 45 exécutions indépendantes : 44 extractions valides, une omission "
        "Epigenomics 41→50, six aliases exacts supprimés, 38 workloads uniques. Les targets 30/40/50 1000Genome "
        "produisent les mêmes 26 tâches par instance ; option A approuvée avant performance : garder un DAG réel de taille 26 par source.", "",
        f"Distribution des tailles réelles : {dict(sorted(counts.items()))}. "
        "Montage 15, Epigenomics 14, 1000Genome 9. Les subgraphs d'une même source se recouvrent ; "
        "les neuf filenames + SHA-256 définissent les groupes de provenance, pas le champ générique workflow name.", "",
        "Original source URLs, dataset hashes, extraction provenance, task IDs, dependencies et payloads sont préservés "
        "dans dataset_audit.json et source_execution_identifiers.json du gate. Pas de téléchargement. "
        "Les runtimes et shared-file payloads proviennent des traces ; CPU/memory demands sont synthétiques "
        "default-synthetic-v1 (Uniform 0.5–4, seed 7). Extraction seed 1. "
        "Les dépendances internes sont conservées ; les boundary inputs sont supposés disponibles à t=0 sans transfert externe.", "",
        "Séparation vérifiée face à 4 877 fingerprints training/development : aucun fingerprint identique. "
        "Cela n'établit pas l'indépendance statistique des subgraphs internes ni l'absence de toute similarité structurelle.", "",
        "## 4. Matrice expérimentale et équité", "",
        "38 workloads × 3 infrastructures A_generous/B_intermediate/C_constrained × délais 0/5/20 s "
        "× 9 policies = **3 078 évaluations**, 342 conditions appariées par policy. Static feasibility auditée avant exécution. "
        "Aucun cas retiré en fonction de sa performance. FCFS, SJF, Independent FCFS + Min-Finish, "
        "Independent SJF + Min-Finish, Joint Min-Finish, Random feasible et trois PPO. "
        "Les adapters existants sont réutilisés sans nouvelle définition d'algorithme.", "",
        "Fresh environment par évaluation ; observed_only_admission, max_decisions=5000, max_advance_steps=100000. "
        "Les random per-case seeds sont figées par SHA-256(fingerprint, configuration, delay), une réalisation random par condition. "
        "Le candidat n'utilise que static compatibility et observed resources ; actual dynamic resources uniquement à l'admission.", "",
        "## 5. Exécution, intégrité et reproductibilité", "",
        "Commande exacte :", "", "```powershell", command, "```", "",
        "Régression pré-exécution : `python -B -m unittest discover -s tests` : **191/191**, 94.024 s, exit 0. "
        "Le smoke approuvé reste celui de development uniquement : 162/162 complets ; aucune nouvelle sélection sur held-out.", "",
        f"Exécution : {summary['evaluations']} attempted, {summary['completed']} completed, "
        f"{summary['failures']} failed, {summary['truncated']} truncated. "
        f"{integrity['historical_files_unchanged']} fichiers historiques inchangés. "
        f"CampaignGuard valide, {integrity['authorized_output_files']} outputs autorisés ; modèles, sources, configs, "
        "datasets, protocole, manifest et random seeds conformes. Matrice appariée complète sans duplicat policy-condition. "
        f"Missing metrics : {len(integrity['missing_metrics'])} ; non-finite metrics : {len(integrity['nonfinite_metrics'])}.", "",
        "**Limitation d'instrumentation détectée pendant le contrôle sémantique post-campagne : "
        "`observation_wait_time` est unavailable sur les 3 078 évaluations.** "
        "Les JSON bruts contiennent 0.0, mais `EdgeCloudSchedulingEnv._auto_advance_until_decidable_or_done` "
        "appelle `sim._advance()` sans incrémenter `sim._observation_wait_time`. "
        "L'incrément existe uniquement dans le chemin monolithique `EdgeCloudSimulator.run`, non utilisé ici. "
        "Les zéros bruts sont conservés sans modification et ne sont pas interprétés comme une absence d'attente. "
        "L'analyse expose `raw_observation_wait_time=0.0` et `observation_wait_time=null` (champ CSV vide), avec statut explicite. "
        "Les makespans, délais configurés et autres métriques restent exploitables. "
        "Aucune source approuvée modifiée, aucune réexécution held-out. Références : "
        "`Envs/edge_cloud_rl_env.py:164-188,304-305` ; `Envs/edge_cloud_simulator.py:338-345`.", "",
        "L'analyse initiale non livrée du même identifiant est conservée par souci de non-écrasement. "
        "Le présent dossier `_reviewed` fait autorité ; il corrige l'interprétation de ce compteur, pas les résultats bruts.", "",
        "Le working tree initial était propre. Le statut final est non propre uniquement à cause des nouveaux outputs autorisés ; "
        "ceci n'est pas une contamination pré-exécution. Le statut exact avant/après, les hashes et le ledger sont dans integrity_verification.json. "
        "Aucun commit/push automatique ; aucun fichier historique ou source de simulation modifié.", "",
        f"Temps boucle finale (I/O et guard compris, hors chargement initial/finalisation) : "
        f"{summary['total_evaluation_wall_clock_seconds']:.3f} s. Somme simulation wall-clock par cas : "
        f"{summary['simulation_wall_clock_seconds']:.3f} s. Somme policy computation : "
        f"{summary['policy_computation_seconds']:.3f} s. Durée totale du processus mesurée par PowerShell : "
        f"{integrity['execution_receipt']['process_wall_seconds']:.3f} s "
        "(chargement, intégrité initiale/finale et démarrage Python compris), exit 0. "
        "Ces durées réelles ne sont pas des makespans simulés.", "",
        "## 6. Statistiques et résultats globaux", "",
        "Makespans calculés uniquement sur workflows complets ; tous les outcomes restent dans les dénominateurs. "
        "SD = sample standard deviation (ddof=1). IQR = Q75−Q25, quantiles par interpolation linéaire. "
        "Macro = moyenne à poids égal des moyennes des neuf source instances ; pooled = poids égal des 342 conditions. "
        "Les 3 078 évaluations ne sont pas 3 078 observations IID. Pas de p-values, pas de confidence intervals "
        "et aucune affirmation de statistical significance. Les trois seeds sont répétitions d'apprentissage, pas nouvelles source executions.", "",
        mdtable(["Policy", "Complete", "Mean s", "Median s", "SD s", "IQR s", "Source macro s"], [
            [LABELS[r["policy"]], f"{r['completed']}/{r['attempted']}", fmt(r["makespan_mean"]),
             fmt(r["makespan_median"]), fmt(r["makespan_sample_sd"]), fmt(r["makespan_iqr"]),
             fmt(r["source_macro_mean_makespan"])] for r in summaries]), "",
        "### Comparaisons appariées — chaque seed face aux six baselines", "",
        "**Aggregate reduction** = 100×(1−mean(PPO)/mean(Baseline)). "
        "**Mean case reduction** = mean[100×(1−PPO_i/Baseline_i)]. "
        "Ces deux estimands ne sont pas interchangeables. Δ = PPO−baseline (s), négatif favorable à PPO. "
        "Better/equal/worse utilise une tolérance de 1e−9 s. Baseline de makespan nul : réduction relative undefined, jamais remplacée par zéro.", "",
        mdtable(["PPO seed", "Baseline", "Pairs", "B/E/W", "Mean Δ s", "Aggregate %", "Mean case %"], [
            [r["ppo_policy"].rsplit("_", 1)[1], LABELS[r["baseline"]], r["jointly_complete_pairs"],
             f"{r['better']}/{r['equal']}/{r['worse']}", fmt(r["absolute_difference_mean"]),
             fmt(r["aggregate_relative_improvement_pct"]), fmt(r["mean_case_relative_improvement_pct"])]
            for r in paired]), "",
        "### Collectif descriptif des trois seeds, pas une ensemble policy", "",
        mdtable(["Baseline", "Aggregate %", "Mean case %", "Source macro ratio %", "Mean source aggregate %"], [
            [LABELS[r["baseline"]], fmt(r["aggregate_relative_improvement_pct"]),
             fmt(r["mean_case_relative_improvement_pct"]), fmt(r["source_macro_ratio_of_means_improvement_pct"]),
             fmt(r["source_macro_mean_instance_aggregate_improvement_pct"])] for r in cross["collective_paired"]]), "",
    ]
    for section, dimension, title in [
        (7, "family", "Comparaisons par workflow family"),
        (8, "task_count", "Comparaisons par taille réelle"),
        (9, "resource_configuration", "Sensibilité à la pression de ressources"),
        (10, "observation_delay", "Sensibilité au délai d'observation"),
    ]:
        lines += [f"## {section}. {title}", "",
                  mdtable(["Group"]+[LABELS[p]+" (s)" for p in POLICIES], [
                      [value]+[fmt(next(r["makespan_mean"] for r in subgroups if r["dimension"] == dimension
                                       and r["group"] == value and r["policy"] == p)) for p in POLICIES]
                      for value in sorted({r[dimension] for r in raw})]), "",
                  "Les deux réductions relatives, les SD/IQR, completion rates et macro-averages par groupe et seed "
                  "figurent dans subgroup_results.csv et paired_subgroup_comparisons.csv. Aucun missing size interpolé.", ""]
    lines += [
        "## 11. Utilisation, placement et communication", "",
        mdtable(["Policy", "Active CPU %", "Active memory %", "All-node CPU %", "Edge %", "Comm s", "Payload MB"], [
            [LABELS[r["policy"]], fmt(100*r["mean_active_cpu_utilization_mean"]),
             fmt(100*r["mean_active_memory_utilization_mean"]), fmt(100*r["mean_native_cpu_utilization_mean"]),
             fmt(100*r["edge_task_fraction_mean"]), fmt(r["communication_delay_mean"]),
             fmt(r["transferred_bytes_mean"]/1e6)] for r in summaries]), "",
        "Active utilization : moyenne non pondérée des nodes actifs, resource-time/(capacity×union active intervals), "
        "inactive nodes exclus. All-node/native utilization : resource-time/(capacity×makespan) puis moyenne sur tous les nodes, "
        "y compris inactifs. Memory native est disponible dans les CSV. Pas une mesure réelle d'un cluster. "
        "Communication delay est la somme des delays par dépendance, pas une durée critique soustrayable du makespan ; "
        "payload mesure le volume inter-node comptabilisé par le simulateur, pas du network traffic mesuré ni un modèle de congestion. "
        "Edge fraction du tableau est une moyenne des fractions par cas (pas le ratio des tâches poolées).", "",
        rq["RQ6"], "",
        "## 12. Computational overhead", "",
        mdtable(["Policy", "Policy ms/decision", "Mean policy ms/case", "Mean simulation ms/case", "Mean decisions"], [
            [LABELS[r["policy"]], fmt(r["decision_weighted_ms"], 4),
             fmt(1000*r["scheduling_computation_seconds_mean"]),
             fmt(1000*r["simulation_wall_clock_seconds_mean"]), fmt(r["scheduling_decisions_mean"], 2)]
            for r in summaries]), "", rq["RQ7"], "",
        "Les mesures ne comprennent pas le chargement checkpoint, hashing ni output I/O au niveau simulation. "
        "Elles incluent ces coûts dans le temps de campagne selon la frontière documentée. "
        "Pas de GPU, pas d'inférence dans un vrai scheduler Kubernetes ; aucune mesure energy/cost.", "",
        "## 13. Généralisation cross-seed et source-instance", "", rq["RQ5"], "",
        mdtable(["Source instance"]+[LABELS[p]+" mean s" for p in POLICIES], [
            [instance]+[fmt(next(r["makespan_mean"] for r in subgroups if r["dimension"] == "source_instance"
                                and r["group"] == instance and r["policy"] == p)) for p in POLICIES]
            for instance in sorted({r["source_instance"] for r in raw})]), "",
        "## 14. Résultats défavorables et failures", "", rq["RQ8"], "",
        mdtable(["Source instance", "PPO", "Aggregate reduction %", "B/E/W"], [
            [r["group"], r["ppo_policy"].rsplit("_", 1)[1], fmt(r["aggregate_relative_improvement_pct"]),
             f"{r['better']}/{r['equal']}/{r['worse']}"] for r in negatives[:9]]), "",
        f"Outcomes incomplets conservés : {len(failures)}. Tous les cas et comparaisons négatifs restent disponibles, "
        "y compris face à Random feasible. Aucun checkpoint ni configuration n'a été ajusté après lecture des résultats.", "",
        "## 15. Réponses aux research questions", "",
    ]
    for name, text in rq.items():
        lines += [f"### {name}", "", text, ""]
    lines += [
        "## 16. Threats to validity", "",
        "- **External validity** : neuf source executions, trois par famille ; subgraphs connectés limités à 10–50 tâches "
        "(26 pour trois 1000Genome). Pas les workflows complets, pas toutes les classes de scientific workflows.",
        "- **Construct validity** : recorded task runtimes/file payloads, mais synthetic CPU/memory, fixed infrastructure "
        "et modèle de communication sans réseau Kubernetes réel. Les boundary transfers sont exclus.",
        "- **Dependence et weighting** : chevauchement de subgraphs, répétitions delay/config, trois seeds ; "
        "pooled et macro source-instance explicitement séparés. Pas d'inférence IID ni de significance extrapolée.",
        "- **Timing validity** : CPU partagé, ordre fixe des policies, pas de warmup/replicates matériels dédiés ; "
        "les ratios d'overhead sont descriptifs de cette exécution.",
        "- **Observation validity** : naturellement pessimistic delayed observations ; absence de rejected admissions "
        "ne démontre pas robustness à optimistic observations ou external dynamics. Le compteur observation_wait_time "
        "n'est pas instrumenté dans le chemin RL ; aucune analyse de la durée d'attente n'est possible.",
        "- **Selection validity** : C_decay et checkpoints sélectionnés sur development uniquement. "
        "Le test final est unique et les trois seeds sont publiées ; aucune amélioration post-test.", "",
        "## 17. Limitations restantes et artifacts", "",
        "Pas de real Kubernetes deployment validation, pas de proof de convergence, optimalité globale ou catastrophic forgetting. "
        "Une différence empirique de makespan ne suffit pas à prouver un mécanisme causal de généralisation. "
        "Une random realization par cas ; trois training seeds seulement. "
        "Les URLs upstream pointent sur main mais les octets sont pinned par SHA-256. "
        "Les plages de tailles diffèrent par famille ; attention aux comparaisons agrégées entre familles.", "",
        "Artifacts : raw case JSON et CampaignGuard dans le dossier campagne ; policy_results.csv, subgroup_results.csv, "
        "paired_cases.csv, paired_comparisons.csv, paired_subgroup_comparisons.csv, cross_seed_analysis.json, "
        "research_questions.json, integrity_verification.json, postprocessing_validation.json et dix figures "
        "PNG 300 dpi/PDF vectoriels. Le script phase10d_analyze.py permet la reproduction de l'analyse dans un nouveau dossier.", "",
        "## 18. Conclusions", "", rq["RQ1"], "",
        "Le résultat collectif est défavorable face aux cinq heuristiques et favorable face au random scheduling ; il ne justifie ni "
        "la sélection a posteriori d'une seed ni une nouvelle optimisation sur ce held-out. "
        "**PASS pour l'exécution scientifique et l'intégrité ; PARTIAL pour la couverture métrique** "
        "(observation waiting time unavailable), sous les limitations explicites ci-dessus. "
        "Arrêt après Phase 10D, avant Phase 11 et avant rédaction/modification de Chapter 4.", "",
    ]
    (out/"RAPPORT_PHASE10D.md").write_text("\n".join(lines), encoding="utf-8")
    english = [
        "# Phase 10D — Final held-out scientific evaluation", "",
        f"Frozen C_decay checkpoints from seeds 1234/2345/3456 (episodes 575/225/550) were evaluated without "
        f"training or tuning. All {summary['evaluations']} evaluations covered 38 unique extracted workflows from "
        "nine source executions across three workflow families, three infrastructure configurations, three observation "
        "delays and nine policies. Actual DAG sizes were 10, 20, 26, 30, 40 and 50 tasks.", "",
        f"Completed: {summary['completed']}; failures: {summary['failures']}; truncated: {summary['truncated']}. "
        f"Execution commit: `{integrity['pre_execution']['commit']}`. "
        "The initial tree was clean. Protocol, source, configuration, checkpoint, model-parameter and dataset hashes "
        f"were verified, and {integrity['historical_files_unchanged']} historical result files remained unchanged. "
        "All 191 regression tests passed before execution.", "",
        "**Metric coverage is PARTIAL:** observation waiting time is unavailable for all cases. "
        "The RL environment never increments the simulator's waiting-time counter; raw zeros are therefore not evidence "
        "of zero waiting. Raw files remain unchanged, while analysis marks this metric null/unavailable and retains the raw field. "
        "No runner change, retraining or held-out rerun was performed.", "",
        f"The descriptive mean across all three frozen PPO seeds was {ppo_mean:.3f} s "
        f"(equal-source-instance macro mean: {ppo_macro:.3f} s). The fixed FCFS + Min-Finish reference averaged "
        f"{stats[REFERENCE]['makespan_mean']:.3f} s. Aggregate relative makespan reduction was "
        f"{reference['aggregate_relative_improvement_pct']:.3f}%, whereas mean per-case relative reduction was "
        f"{reference['mean_case_relative_improvement_pct']:.3f}%. These are different estimands.", "",
        "The three-seed descriptive average underperformed all five fixed heuristics and outperformed random scheduling. "
        "None of the individual PPO seeds improved aggregate makespan over the fixed FCFS + Min-Finish reference. "
        "No favorable seed is selected after testing.", "",
        mdtable(["Policy", "Mean (s)", "Median (s)", "Sample SD (s)", "IQR (s)"], [
            [LABELS[r["policy"]], fmt(r["makespan_mean"]), fmt(r["makespan_median"]),
             fmt(r["makespan_sample_sd"]), fmt(r["makespan_iqr"])] for r in summaries]), "",
        "Family-specific aggregate reductions relative to the fixed reference: " +
        "; ".join(f"{v}: {imp:.3f}%" for v, _, _, imp in family_results)+".", "",
        f"Across seeds, the sample SD of global mean makespans was {cross['sample_sd_of_seed_global_means']:.3f} s. "
        f"PPO was worse in {reference['worse']}, equal in {reference['equal']} and better in {reference['better']} "
        f"of {reference['jointly_complete_pairs']} paired seed-condition comparisons against the fixed reference. "
        "The averaged seed result is not an ensemble scheduling policy.", "",
        f"Measured neural policy computation was {ppo_ms:.4f} ms/decision versus {ref_ms:.4f} ms/decision "
        f"for the reference. The evaluation loop took {summary['total_evaluation_wall_clock_seconds']:.3f} s, "
        "including campaign I/O and provenance checks but excluding initial loading and finalization. "
        "This real computational time is distinct from simulated workflow makespan.", "",
        "These are scientific simulation results, not a real Kubernetes deployment. Trace runtimes and payloads are "
        "recorded, while CPU/memory demands are synthetic. Overlapping subgraphs and repeated conditions are dependent; "
        "the nine source executions are the principal provenance groups. Only three source instances per family and "
        "three PPO seeds are available. Naturally pessimistic observations do not test optimistic resource estimates. "
        "No convergence, global optimality, catastrophic forgetting or unsupported statistical significance is claimed. "
        "No post-test model selection or tuning was performed.", "",
    ]
    (out/"SCIENTIFIC_SUMMARY_EN.md").write_text("\n".join(english), encoding="utf-8")


def main():
    global EXISTING_SEALS, EVIDENCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--existing-analysis-seal", type=Path, action="append", default=[])
    parser.add_argument("--verification-evidence", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    EXISTING_SEALS = [(root/p).resolve() for p in args.existing_analysis_seal]
    EVIDENCE = read(root/args.verification_evidence) if args.verification_evidence else None
    sys.path.insert(0, str(root))
    campaign = (root/args.campaign).resolve()
    out = args.output or root/"results"/"phase10_heldout_analysis"/campaign.name
    if out.exists():
        raise FileExistsError(out)
    raw, protocol, models, manifest, integrity = verify(root, campaign)
    summaries, subgroups, pairs, paired, paired_subgroups, cross = analyze(raw)
    # Validate aggregation against an independent NumPy reduction before publishing.
    for row in summaries:
        values = np.array([r["makespan"] for r in raw if r["policy"] == row["policy"] and r["completed"]])
        assert np.isclose(row["makespan_mean"], values.mean(), rtol=0, atol=1e-9)
        assert np.isclose(row["makespan_sample_sd"], values.std(ddof=1), rtol=0, atol=1e-9)
        assert row["attempted"] == 342
    for row in paired:
        assert row["better"]+row["equal"]+row["worse"] == row["jointly_complete_pairs"]
        rs = [r for r in pairs if r["ppo_policy"] == row["ppo_policy"] and r["baseline"] == row["baseline"] and r["jointly_complete"]]
        assert np.isclose(row["absolute_difference_mean"], np.mean(
            np.array([r["ppo_makespan"] for r in rs])-np.array([r["baseline_makespan"] for r in rs])), atol=1e-9)
    out.mkdir(parents=True, exist_ok=False)
    dump(out/"integrity_verification.json", integrity)
    scalar_raw = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in raw]
    csv_write(out/"all_evaluations.csv", scalar_raw)
    csv_write(out/"policy_results.csv", summaries)
    csv_write(out/"subgroup_results.csv", subgroups)
    csv_write(out/"paired_cases.csv", pairs)
    csv_write(out/"paired_comparisons.csv", paired)
    csv_write(out/"paired_subgroup_comparisons.csv", paired_subgroups)
    dump(out/"cross_seed_analysis.json", cross)
    dump(out/"analysis_definitions.json", {
        "fixed_reference": REFERENCE, "sd": "sample, ddof=1", "quantiles": "NumPy linear",
        "paired_delta": "PPO minus baseline; negative favors PPO",
        "ratio_reduction": "100*(1-mean(PPO)/mean(baseline))",
        "mean_case_reduction": "mean(100*(1-PPO_i/baseline_i))",
        "source_macro": "Equal-weight source-instance means; ratio of macro means and mean of instance ratios separately reported",
        "collective": "Descriptive three-seed average, not ensemble policy nor extra independent source executions",
        "uncertainty": "Descriptive only; no IID inference, p-values or confidence intervals",
        "observation_wait_time": "Unavailable: RL path does not update the simulator counter; raw zeros preserved separately, not measurements",
        "completion_policy": protocol["analysis_protocol"]["incomplete_cases"],
        "comparators": BASELINES, "tolerance_seconds": 1e-9,
        "source_group_count": 9, "distinct_workflows": len(manifest["workloads"]),
        "software_versions": {"python": sys.version, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    })
    figures(out, raw, summaries, subgroups, pairs, cross)
    report(out, raw, summaries, subgroups, paired, paired_subgroups, cross, integrity, models, protocol)
    shutil.copyfile(__file__, out/"phase10d_analyze.py")
    png = list((out/"figures").glob("*.png"))
    pdf = list((out/"figures").glob("*.pdf"))
    assert len(png) == len(pdf) == 10
    for path in png+pdf:
        assert path.stat().st_size > 1000
    dump(out/"postprocessing_validation.json", {
        "assessment": "PARTIAL metric coverage; PASS aggregation and integrity", "all_policy_denominators_342": True,
        "paired_better_equal_worse_denominators_verified": True,
        "independent_numpy_mean_sd_difference_checks": True,
        "figures_png": len(png), "figures_pdf": len(pdf), "dpi": 300,
        "raw_case_count": len(raw), "paired_case_count": len(pairs),
        "historical_results_preserved": True,
        "campaign_source_unmodified": True, "no_training_or_scheduling_in_analysis": True,
        "unavailable_metric": "observation_wait_time (all 3078 cases)",
    })
    dump(out/"delivery_sha256.json", {p.relative_to(root).as_posix(): sha(p)
                                    for p in sorted(out.rglob("*")) if p.is_file()})
    print(json.dumps({"analysis": str(out), "policies": summaries, "collective": cross["collective_paired"]},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
