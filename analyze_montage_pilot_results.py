"""Phase 4 preliminary statistical analysis and figures for the Montage pilot campaign.

Reads results/pegasus_pilot/pilot_results.csv (produced by
run_montage_pilot_experiments.py) and produces:
- results/pegasus_pilot/aggregated_stats.csv (descriptive stats per size/policy)
- results/pegasus_pilot/normalized_makespan.csv (paired, per-workload)
- results/pegasus_pilot/figures/figure{1..6}.{png,pdf}

All figures are generated from actual experimental results only. No values
are fabricated or smoothed. This is a pilot study: 5 (possibly overlapping)
sub-workflows per size extracted from one source DAG, not independent
Pegasus instances.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results/pegasus_pilot")
FIGURES_DIR = RESULTS_DIR / "figures"
PILOT_CSV = RESULTS_DIR / "pilot_results.csv"

COLORS = {
    "fcfs": "#1f77b4",
    "sjf": "#ff7f0e",
    "min_finish": "#2ca02c",
    "stale_min_finish": "#d62728",
}


def load_rows():
    with PILOT_CSV.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key in ("task_count", "edge_count", "dag_depth"):
            row[key] = int(row[key])
        for key in ("makespan_seconds", "communication_delay_seconds", "transferred_bytes",
                    "mean_cpu_utilization", "mean_memory_utilization",
                    "simulation_wall_clock_seconds", "completion_rate", "observation_delay_seconds"):
            row[key] = float(row[key]) if row[key] not in ("", None) else None
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task_count"], row["policy"])].append(row)
    stats_rows = []
    for (size, policy), group in sorted(groups.items()):
        makespans = [r["makespan_seconds"] for r in group if r["status"] == "ok"]
        completion_rates = [r["completion_rate"] for r in group]
        stats_rows.append({
            "task_count": size,
            "policy": policy,
            "n_runs": len(group),
            "n_ok": len(makespans),
            "mean_makespan": statistics.mean(makespans) if makespans else "",
            "median_makespan": statistics.median(makespans) if makespans else "",
            "stdev_makespan": statistics.stdev(makespans) if len(makespans) > 1 else 0.0,
            "min_makespan": min(makespans) if makespans else "",
            "max_makespan": max(makespans) if makespans else "",
            "completion_rate": statistics.mean(completion_rates) if completion_rates else "",
        })
    return stats_rows


def normalized_makespan(rows):
    """Policy makespan / FCFS makespan, paired per workflow_id, only when the
    matching FCFS run succeeded with a positive makespan."""
    fcfs_by_workflow = {
        r["workflow_id"]: r["makespan_seconds"]
        for r in rows if r["policy"] == "fcfs" and r["status"] == "ok"
        and r["makespan_seconds"] and r["makespan_seconds"] > 0
    }
    out_rows = []
    for row in rows:
        fcfs_makespan = fcfs_by_workflow.get(row["workflow_id"])
        normalized = ""
        if fcfs_makespan and row["status"] == "ok" and row["makespan_seconds"] is not None:
            normalized = row["makespan_seconds"] / fcfs_makespan
        out_rows.append({
            "workflow_id": row["workflow_id"],
            "task_count": row["task_count"],
            "policy": row["policy"],
            "makespan_seconds": row["makespan_seconds"],
            "fcfs_makespan_seconds": fcfs_makespan if fcfs_makespan else "",
            "normalized_makespan": normalized,
        })
    return out_rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_fig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure1(stats_rows):
    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in ("fcfs", "sjf", "min_finish"):
        data = sorted((r["task_count"], r["mean_makespan"]) for r in stats_rows if r["policy"] == policy)
        xs, ys = zip(*data)
        ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Mean makespan (seconds)")
    ax.set_title("Pilot Experiment: Mean Makespan vs Workflow Size\n(5 overlapping sub-workflows per size, fresh observations)")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "figure1_mean_makespan_vs_size")


def figure2(norm_rows):
    fig, ax = plt.subplots(figsize=(6, 4))
    fresh_policies = ("fcfs", "sjf", "min_finish")
    by_policy_size = defaultdict(list)
    for row in norm_rows:
        if row["policy"] in fresh_policies and row["normalized_makespan"] != "":
            by_policy_size[(row["policy"], row["task_count"])].append(row["normalized_makespan"])
    for policy in ("fcfs", "sjf", "min_finish"):
        data = sorted(
            (size, statistics.mean(vals))
            for (p, size), vals in by_policy_size.items() if p == policy
        )
        if not data:
            continue
        xs, ys = zip(*data)
        ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="FCFS reference (1.0)")
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Mean normalized makespan (policy / FCFS)")
    ax.set_title("Pilot Experiment: Normalized Makespan vs Workflow Size\n(mean of 5 overlapping sub-workflows per size)")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "figure2_normalized_makespan_vs_size")


def figure3(rows):
    sizes = sorted(set(r["task_count"] for r in rows))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = []
    labels = []
    box_data = []
    width = 0.25
    policies = ("fcfs", "sjf", "min_finish")
    for i, size in enumerate(sizes):
        for j, policy in enumerate(policies):
            vals = [r["makespan_seconds"] for r in rows
                     if r["task_count"] == size and r["policy"] == policy and r["status"] == "ok"]
            pos = i + (j - 1) * width
            positions.append(pos)
            box_data.append(vals)
    bp = ax.boxplot(box_data, positions=positions, widths=width * 0.9, patch_artist=True)
    for patch, idx in zip(bp["boxes"], range(len(box_data))):
        policy = policies[idx % len(policies)]
        patch.set_facecolor(COLORS[policy])
        patch.set_alpha(0.6)
    for i, size in enumerate(sizes):
        for j, policy in enumerate(policies):
            vals = [r["makespan_seconds"] for r in rows
                     if r["task_count"] == size and r["policy"] == policy and r["status"] == "ok"]
            pos = i + (j - 1) * width
            ax.scatter([pos] * len(vals), vals, color="black", s=10, zorder=5)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Makespan (seconds)")
    ax.set_title("Pilot Experiment: Makespan Distribution (n=5 workloads per size, points shown)")
    handles = [plt.Line2D([0], [0], color=COLORS[p], lw=6, alpha=0.6, label=p) for p in policies]
    ax.legend(handles=handles)
    ax.grid(alpha=0.3)
    save_fig(fig, "figure3_makespan_distribution")


def figure4(rows):
    pairs = []
    by_workflow = defaultdict(dict)
    for r in rows:
        if r["policy"] in ("min_finish", "stale_min_finish") and r["status"] == "ok":
            by_workflow[r["workflow_id"]][r["policy"]] = r["makespan_seconds"]
    for workflow_id, vals in sorted(by_workflow.items()):
        if "min_finish" in vals and "stale_min_finish" in vals:
            pairs.append((workflow_id, vals["min_finish"], vals["stale_min_finish"]))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = range(len(pairs))
    fresh_vals = [p[1] for p in pairs]
    stale_vals = [p[2] for p in pairs]
    width = 0.35
    ax.bar([x - width / 2 for x in xs], fresh_vals, width, label="min_finish (fresh)", color=COLORS["min_finish"])
    ax.bar([x + width / 2 for x in xs], stale_vals, width, label="stale_min_finish (delay=5.0s)", color=COLORS["stale_min_finish"])
    ax.set_xticks(list(xs))
    ax.set_xticklabels([p[0].replace("montage-sub-", "") for p in pairs], rotation=60, ha="right", fontsize=7)
    ax.set_xlabel("Workload (paired)")
    ax.set_ylabel("Makespan (seconds)")
    ax.set_title("Pilot Experiment: Effect of Delayed Resource Observations\n(paired workloads, min_finish vs stale_min_finish)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "figure4_observation_delay_effect")


def figure5(stats_source_rows):
    sizes = sorted(set(r["task_count"] for r in stats_source_rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.25
    policies = ("fcfs", "sjf", "min_finish")
    for j, policy in enumerate(policies):
        means = []
        for size in sizes:
            vals = [r["communication_delay_seconds"] for r in stats_source_rows
                     if r["task_count"] == size and r["policy"] == policy and r["status"] == "ok"]
            means.append(statistics.mean(vals) if vals else 0.0)
        xs = [i + (j - 1) * width for i in range(len(sizes))]
        ax.bar(xs, means, width, label=policy, color=COLORS[policy])
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Mean cumulative communication delay (seconds)\n(sum of per-dependency transfer times: latency + size/bandwidth)")
    ax.set_title("Pilot Experiment: Communication Cost Comparison")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "figure5_communication_cost")


def figure6(rows):
    sizes = sorted(set(r["task_count"] for r in rows))
    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in ("fcfs", "sjf", "min_finish", "stale_min_finish"):
        data = []
        for size in sizes:
            vals = [r["simulation_wall_clock_seconds"] for r in rows
                     if r["task_count"] == size and r["policy"] == policy]
            if vals:
                data.append((size, statistics.mean(vals)))
        if not data:
            continue
        xs, ys = zip(*data)
        ax.plot(xs, [y * 1000 for y in ys], marker="o", label=policy, color=COLORS[policy])
    ax.set_xlabel("Number of tasks")
    ax.set_ylabel("Mean simulation wall-clock runtime (ms)")
    ax.set_title("Pilot Experiment: Simulator Wall-Clock Runtime vs Workflow Size")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "figure6_simulation_runtime")


def main():
    rows = load_rows()
    stats_rows = aggregate(rows)
    write_csv(stats_rows, RESULTS_DIR / "aggregated_stats.csv")
    norm_rows = normalized_makespan(rows)
    write_csv(norm_rows, RESULTS_DIR / "normalized_makespan.csv")

    figure1(stats_rows)
    figure2(norm_rows)
    figure3(rows)
    figure4(rows)
    figure5(rows)
    figure6(rows)

    print("Aggregated stats:")
    for r in stats_rows:
        print(
            f"  size={r['task_count']:4d} policy={r['policy']:17s} "
            f"n={r['n_ok']}/{r['n_runs']} mean={r['mean_makespan']:.3f} "
            f"median={r['median_makespan']:.3f} std={r['stdev_makespan']:.3f} "
            f"min={r['min_makespan']:.3f} max={r['max_makespan']:.3f} "
            f"completion_rate={r['completion_rate']:.3f}"
        )
    print(f"\nWrote figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
