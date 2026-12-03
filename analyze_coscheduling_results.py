"""Phase 6, Task 8/9 — Paired analysis and figures for the independent vs.
joint co-scheduling campaign.

Reads results/pegasus_coscheduling/coscheduling_results.csv and writes
aggregated statistics, paired-difference tables, and figures into the same
directory. Does not touch results/pegasus_pilot/ or results/pegasus_sensitivity/.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results/pegasus_coscheduling")
FIGURES_DIR = RESULTS_DIR / "figures"

COLORS = {
    "independent_fcfs_min_finish": "#1f77b4",
    "independent_sjf_min_finish": "#ff7f0e",
    "joint_min_finish": "#2ca02c",
}
LABELS = {
    "independent_fcfs_min_finish": "Independent FCFS + min-finish node",
    "independent_sjf_min_finish": "Independent SJF + min-finish node",
    "joint_min_finish": "Joint min-finish (task, node)",
}
TOLERANCE = 1e-6  # seconds; below this, makespans are considered "equal"

NUM_FIELDS = [
    "task_count", "makespan_seconds", "completion_rate", "mean_cpu_utilization",
    "mean_memory_utilization", "communication_delay_seconds", "transferred_bytes",
    "edge_task_count", "cloud_task_count", "candidate_pairs_evaluated",
    "simulation_wall_clock_seconds",
]


def load():
    with (RESULTS_DIR / "coscheduling_results.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for field in NUM_FIELDS:
            if row.get(field, "") not in ("", None):
                row[field] = float(row[field])
    return rows


def save_fig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def paired_analysis(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    by_key = {(r["config_id"], r["workflow_id"], r["strategy"]): r for r in ok}
    configs = sorted({r["config_id"] for r in ok})
    workflows = sorted({r["workflow_id"] for r in ok})

    paired_rows = []
    for config in configs:
        for workflow_id in workflows:
            joint = by_key.get((config, workflow_id, "joint_min_finish"))
            if joint is None:
                continue
            for baseline in ("independent_fcfs_min_finish", "independent_sjf_min_finish"):
                base = by_key.get((config, workflow_id, baseline))
                if base is None:
                    continue
                base_m = base["makespan_seconds"]
                joint_m = joint["makespan_seconds"]
                diff = base_m - joint_m
                improvement_pct = 100.0 * diff / base_m if base_m else 0.0
                if abs(diff) <= TOLERANCE:
                    outcome = "equal"
                elif diff > 0:
                    outcome = "joint_better"
                else:
                    outcome = "joint_worse"
                paired_rows.append({
                    "config_id": config,
                    "workflow_id": workflow_id,
                    "task_count": int(joint["task_count"]),
                    "baseline_strategy": baseline,
                    "baseline_makespan": base_m,
                    "joint_makespan": joint_m,
                    "absolute_difference_seconds": diff,
                    "improvement_percent": improvement_pct,
                    "outcome": outcome,
                })

    path = RESULTS_DIR / "paired_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(paired_rows[0].keys()))
        writer.writeheader()
        writer.writerows(paired_rows)

    summary_rows = []
    for baseline in ("independent_fcfs_min_finish", "independent_sjf_min_finish"):
        for config in configs + ["ALL"]:
            subset = [p for p in paired_rows
                      if p["baseline_strategy"] == baseline
                      and (config == "ALL" or p["config_id"] == config)]
            if not subset:
                continue
            improvements = [p["improvement_percent"] for p in subset]
            diffs = [p["absolute_difference_seconds"] for p in subset]
            n_better = sum(1 for p in subset if p["outcome"] == "joint_better")
            n_equal = sum(1 for p in subset if p["outcome"] == "equal")
            n_worse = sum(1 for p in subset if p["outcome"] == "joint_worse")
            summary_rows.append({
                "baseline_strategy": baseline,
                "config_id": config,
                "n_workloads": len(subset),
                "mean_improvement_percent": statistics.mean(improvements),
                "median_improvement_percent": statistics.median(improvements),
                "stdev_improvement_percent": statistics.stdev(improvements) if len(improvements) > 1 else 0.0,
                "mean_makespan_baseline": statistics.mean(p["baseline_makespan"] for p in subset),
                "mean_makespan_joint": statistics.mean(p["joint_makespan"] for p in subset),
                "median_makespan_baseline": statistics.median(p["baseline_makespan"] for p in subset),
                "median_makespan_joint": statistics.median(p["joint_makespan"] for p in subset),
                "n_joint_better": n_better,
                "n_equal": n_equal,
                "n_joint_worse": n_worse,
                "tolerance_seconds": TOLERANCE,
            })
    summary_path = RESULTS_DIR / "paired_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    return paired_rows, summary_rows


def aggregate(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    groups = defaultdict(list)
    for r in ok:
        groups[(r["config_id"], int(r["task_count"]), r["strategy"])].append(r)
    agg_rows = []
    for key, subset in sorted(groups.items()):
        config, size, strategy = key
        makespans = [r["makespan_seconds"] for r in subset]
        overhead = [r["candidate_pairs_evaluated"] for r in subset]
        wall = [r["simulation_wall_clock_seconds"] for r in subset]
        agg_rows.append({
            "config_id": config, "task_count": size, "strategy": strategy, "n": len(subset),
            "mean_makespan": statistics.mean(makespans),
            "median_makespan": statistics.median(makespans),
            "stdev_makespan": statistics.stdev(makespans) if len(makespans) > 1 else 0.0,
            "mean_candidate_pairs_evaluated": statistics.mean(overhead),
            "mean_simulation_wall_clock_seconds": statistics.mean(wall),
            "mean_completion_rate": statistics.mean(r["completion_rate"] for r in subset),
            "mean_edge_task_count": statistics.mean(r["edge_task_count"] for r in subset),
            "mean_cloud_task_count": statistics.mean(r["cloud_task_count"] for r in subset),
            "mean_communication_delay_seconds": statistics.mean(r["communication_delay_seconds"] for r in subset),
        })
    path = RESULTS_DIR / "aggregated_stats.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(agg_rows[0].keys()))
        writer.writeheader()
        writer.writerows(agg_rows)
    return agg_rows


def figure1_makespan_by_size(agg_rows):
    configs = sorted({r["config_id"] for r in agg_rows})
    fig, axes = plt.subplots(1, len(configs), figsize=(6 * len(configs), 4.5), sharey=False)
    if len(configs) == 1:
        axes = [axes]
    for ax, config in zip(axes, configs):
        for strategy in STRATEGIES_ORDER:
            data = sorted((r["task_count"], r["mean_makespan"]) for r in agg_rows
                          if r["config_id"] == config and r["strategy"] == strategy)
            xs, ys = zip(*data)
            ax.plot(xs, ys, marker="o", label=LABELS[strategy], color=COLORS[strategy])
        ax.set_title(f"{config}")
        ax.set_xlabel("Number of tasks")
        ax.set_ylabel("Mean makespan (seconds)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Figure 1 (descriptive): Independent vs. Joint Makespan by Workflow Size\n"
                 "(25 overlapping Montage sub-workflows, 5 per size, fresh observations)")
    save_fig(fig, "figure1_makespan_by_size")


def figure2_normalized_makespan(rows):
    ok = [r for r in rows if r["status"] == "ok"]
    by_key = {(r["config_id"], r["workflow_id"], r["strategy"]): r for r in ok}
    configs = sorted({r["config_id"] for r in ok})
    sizes = sorted({int(r["task_count"]) for r in ok})
    fig, axes = plt.subplots(1, len(configs), figsize=(6 * len(configs), 4.5))
    if len(configs) == 1:
        axes = [axes]
    for ax, config in zip(axes, configs):
        for strategy in STRATEGIES_ORDER:
            norm_by_size = defaultdict(list)
            for r in ok:
                if r["config_id"] != config or r["strategy"] != strategy:
                    continue
                base = by_key.get((config, r["workflow_id"], "independent_fcfs_min_finish"))
                if base is None or not base["makespan_seconds"]:
                    continue
                norm_by_size[int(r["task_count"])].append(r["makespan_seconds"] / base["makespan_seconds"])
            data = sorted((size, statistics.mean(vals)) for size, vals in norm_by_size.items())
            xs, ys = zip(*data)
            ax.plot(xs, ys, marker="o", label=LABELS[strategy], color=COLORS[strategy])
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(config)
        ax.set_xlabel("Number of tasks")
        ax.set_ylabel("Mean makespan normalized to independent FCFS")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Figure 2 (descriptive): Normalized Makespan Relative to Independent FCFS")
    save_fig(fig, "figure2_normalized_makespan")


def figure3_paired_improvements(paired_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, baseline in zip(axes, ("independent_fcfs_min_finish", "independent_sjf_min_finish")):
        subset = [p for p in paired_rows if p["baseline_strategy"] == baseline]
        subset.sort(key=lambda p: (p["config_id"], p["task_count"], p["workflow_id"]))
        xs = range(len(subset))
        colors = ["#2ca02c" if p["improvement_percent"] > 0 else "#d62728" for p in subset]
        ax.bar(xs, [p["improvement_percent"] for p in subset], color=colors)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(f"Joint improvement over {LABELS[baseline]}")
        ax.set_xlabel("Workload index (sorted by config, size, seed)")
        ax.set_ylabel("Improvement (%) = 100*(baseline - joint)/baseline")
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Figure 3 (descriptive): Paired Joint Scheduling Improvements per Workload\n"
                 "(green = joint better, red = joint worse)")
    save_fig(fig, "figure3_paired_improvements")


def figure4_better_equal_worse(summary_rows):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    labels = []
    better, equal, worse = [], [], []
    for row in summary_rows:
        if row["config_id"] != "ALL":
            continue
        labels.append(LABELS[row["baseline_strategy"]])
        better.append(row["n_joint_better"])
        equal.append(row["n_equal"])
        worse.append(row["n_joint_worse"])
    xs = range(len(labels))
    ax.bar(xs, better, label="Joint better", color="#2ca02c")
    ax.bar(xs, equal, bottom=better, label="Equal (tol=1e-6s)", color="#7f7f7f")
    ax.bar(xs, worse, bottom=[b + e for b, e in zip(better, equal)], label="Joint worse", color="#d62728")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Number of workloads (out of 50 per baseline: 25 workloads x 2 configs)")
    ax.set_title("Figure 4 (descriptive): Joint Better / Equal / Worse Distribution")
    ax.legend()
    save_fig(fig, "figure4_better_equal_worse")


def figure5_utilization(agg_rows):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    configs = sorted({r["config_id"] for r in agg_rows})
    width = 0.25
    xs_base = range(len(configs))
    for j, strategy in enumerate(STRATEGIES_ORDER):
        means = []
        for config in configs:
            subset = [r for r in agg_rows if r["config_id"] == config and r["strategy"] == strategy]
            edge = sum(r["mean_edge_task_count"] for r in subset)
            cloud = sum(r["mean_cloud_task_count"] for r in subset)
            means.append(edge / (edge + cloud) if (edge + cloud) else 0.0)
        xs = [x + (j - 1) * width for x in xs_base]
        ax.bar(xs, means, width, label=LABELS[strategy], color=COLORS[strategy])
    ax.set_xticks(list(xs_base))
    ax.set_xticklabels(configs)
    ax.set_ylabel("Mean Edge task placement share")
    ax.set_title("Figure 5 (descriptive): Resource Utilization Comparison\n(Edge task placement share, aggregated over all sizes)")
    ax.legend(fontsize=8)
    save_fig(fig, "figure5_utilization_comparison")


def figure6_communication(agg_rows):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sizes = sorted({r["task_count"] for r in agg_rows})
    configs = sorted({r["config_id"] for r in agg_rows})
    for config in configs:
        for strategy in STRATEGIES_ORDER:
            data = sorted((r["task_count"], r["mean_communication_delay_seconds"]) for r in agg_rows
                          if r["config_id"] == config and r["strategy"] == strategy)
            xs, ys = zip(*data)
            ax.plot(xs, ys, marker="o", linestyle="-" if config == "A_generous" else "--",
                    label=f"{LABELS[strategy]} ({config})", color=COLORS[strategy],
                    alpha=1.0 if config == "A_generous" else 0.6)
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Mean cumulative communication delay (seconds)")
    ax.set_title("Figure 6 (descriptive): Communication Cost Comparison\n(solid = A_generous, dashed = C_constrained)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    save_fig(fig, "figure6_communication_cost_comparison")


def figure7_overhead(agg_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    configs = sorted({r["config_id"] for r in agg_rows})
    for config, ax in zip(configs, axes):
        for strategy in STRATEGIES_ORDER:
            data = sorted((r["task_count"], r["mean_candidate_pairs_evaluated"]) for r in agg_rows
                          if r["config_id"] == config and r["strategy"] == strategy)
            xs, ys = zip(*data)
            ax.plot(xs, ys, marker="o", label=LABELS[strategy], color=COLORS[strategy])
        ax.set_xlabel("Number of tasks")
        ax.set_ylabel("Mean candidate (task, node) pairs evaluated")
        ax.set_title(config)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Figure 7 (descriptive): Scheduling Computational Overhead\n"
                 "(candidate pairs evaluated is a consistent, policy-semantics-preserving instrumentation counter;\n"
                 "not a measure of simulated makespan)")
    save_fig(fig, "figure7_computational_overhead")


STRATEGIES_ORDER = ("independent_fcfs_min_finish", "independent_sjf_min_finish", "joint_min_finish")


def main():
    rows = load()
    paired_rows, summary_rows = paired_analysis(rows)
    agg_rows = aggregate(rows)

    figure1_makespan_by_size(agg_rows)
    figure2_normalized_makespan(rows)
    figure3_paired_improvements(paired_rows)
    figure4_better_equal_worse(summary_rows)
    figure5_utilization(agg_rows)
    figure6_communication(agg_rows)
    figure7_overhead(agg_rows)

    print(f"Wrote paired_comparison.csv ({len(paired_rows)} rows), paired_summary.csv ({len(summary_rows)} rows), "
          f"aggregated_stats.csv ({len(agg_rows)} rows)")
    print(f"Figures written to {FIGURES_DIR}")

    print("\n--- Paired summary ---")
    for row in summary_rows:
        print(f"  baseline={row['baseline_strategy']:30s} config={row['config_id']:14s} n={row['n_workloads']:3.0f} "
              f"mean_improvement={row['mean_improvement_percent']:7.2f}% median={row['median_improvement_percent']:7.2f}% "
              f"better={row['n_joint_better']:.0f} equal={row['n_equal']:.0f} worse={row['n_joint_worse']:.0f}")


if __name__ == "__main__":
    main()
