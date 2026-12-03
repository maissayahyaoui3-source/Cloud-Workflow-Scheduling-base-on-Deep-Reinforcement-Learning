"""Phase 5 analysis and figures for sensitivity/scalability experiments.

Reads CSVs from results/pegasus_sensitivity/ (produced by
run_montage_sensitivity_experiments.py) and writes aggregated statistics and
figures into the same directory tree. Does not touch results/pegasus_pilot/.
"""

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("results/pegasus_sensitivity")
FIGURES_DIR = RESULTS_DIR / "figures"

COLORS = {
    "fcfs": "#1f77b4",
    "sjf": "#ff7f0e",
    "min_finish": "#2ca02c",
    "stale_min_finish": "#d62728",
}
CONFIG_COLORS = {"A_generous": "#1f77b4", "B_intermediate": "#ff7f0e", "C_constrained": "#2ca02c"}


def load(name, numeric_fields):
    with (RESULTS_DIR / name).open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for field in numeric_fields:
            if row.get(field, "") not in ("", None):
                row[field] = float(row[field])
    return rows


def save_fig(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


NUM_FIELDS_1 = ["task_count", "makespan_seconds", "completion_rate", "edge_task_count",
                "cloud_task_count", "inter_node_dependencies", "communication_delay_seconds",
                "transferred_bytes", "simulation_wall_clock_seconds"]


def figures_1_2_3(rows1):
    ok = [r for r in rows1 if r["status"] == "ok"]
    sizes = sorted(set(r["task_count"] for r in ok))
    configs = ["A_generous", "B_intermediate", "C_constrained"]

    # Figure 1: mean makespan vs size, one subplot per config, lines per policy.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for ax, config in zip(axes, configs):
        for policy in ("fcfs", "sjf", "min_finish"):
            data = sorted(
                (size, statistics.mean([r["makespan_seconds"] for r in ok
                                        if r["config_id"] == config and r["policy"] == policy
                                        and r["task_count"] == size]))
                for size in sizes
            )
            xs, ys = zip(*data)
            ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
        ax.set_title(config)
        ax.set_xlabel("Number of tasks")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean makespan (seconds)")
    axes[0].legend()
    fig.suptitle("Figure 1 (descriptive): Mean Makespan vs Workflow Size by Resource Capacity Regime\n"
                 "(25 overlapping Montage sub-workflows, 5 per size)")
    save_fig(fig, "figure1_makespan_vs_size_by_config")

    # Figure 2: grouped bars, makespan across resource configs (aggregated over all sizes), per policy.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.25
    for j, policy in enumerate(("fcfs", "sjf", "min_finish")):
        means = [
            statistics.mean([r["makespan_seconds"] for r in ok if r["config_id"] == c and r["policy"] == policy])
            for c in configs
        ]
        xs = [i + (j - 1) * width for i in range(len(configs))]
        ax.bar(xs, means, width, label=policy, color=COLORS[policy])
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs)
    ax.set_ylabel("Mean makespan across all 25 workloads (seconds)")
    ax.set_title("Figure 2 (descriptive): Makespan Across Resource Pressure Configurations")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "figure2_makespan_across_resource_configs")

    # Figure 3: edge vs cloud placement share per config (aggregated over policies/workloads).
    fig, ax = plt.subplots(figsize=(6, 4))
    edge_shares = []
    for c in configs:
        subset = [r for r in ok if r["config_id"] == c]
        total_edge = sum(r["edge_task_count"] for r in subset)
        total_cloud = sum(r["cloud_task_count"] for r in subset)
        edge_shares.append(total_edge / (total_edge + total_cloud) if (total_edge + total_cloud) else 0.0)
    cloud_shares = [1 - s for s in edge_shares]
    ax.bar(configs, edge_shares, label="Edge", color="#2ca02c")
    ax.bar(configs, cloud_shares, bottom=edge_shares, label="Cloud", color="#1f77b4")
    ax.set_ylabel("Task placement share")
    ax.set_title("Figure 3 (descriptive): Edge vs Cloud Placement Distribution\n(aggregated over FCFS/SJF/min_finish, 25 workloads)")
    ax.legend()
    save_fig(fig, "figure3_edge_vs_cloud_placement")


def figure4_5_bandwidth(rows2a):
    ok = [r for r in rows2a if r["status"] == "ok"]
    bws = sorted(set(r["wan_bandwidth_mbps"] for r in ok))

    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in ("fcfs", "sjf", "min_finish"):
        data = [(bw, statistics.mean([r["makespan_seconds"] for r in ok if r["wan_bandwidth_mbps"] == bw and r["policy"] == policy])) for bw in bws]
        xs, ys = zip(*data)
        ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
    ax.set_xscale("log")
    ax.set_xlabel("WAN bandwidth (Mbps, log scale)")
    ax.set_ylabel("Mean makespan (seconds)")
    ax.set_title("Figure 4 (descriptive): Makespan vs WAN Bandwidth\n(latency fixed at 30ms, Config C_constrained, 25 workloads)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    save_fig(fig, "figure4_makespan_vs_bandwidth")

    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in ("fcfs", "sjf", "min_finish"):
        data = [(bw, statistics.mean([r["communication_delay_seconds"] for r in ok if r["wan_bandwidth_mbps"] == bw and r["policy"] == policy])) for bw in bws]
        xs, ys = zip(*data)
        ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
    ax.set_xscale("log")
    ax.set_xlabel("WAN bandwidth (Mbps, log scale)")
    ax.set_ylabel("Mean cumulative communication delay (seconds)")
    ax.set_title("Figure 6 (descriptive): Cumulative Communication Delay vs WAN Bandwidth")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    save_fig(fig, "figure6_communication_delay_vs_bandwidth")


def figure5_latency(rows2b):
    ok = [r for r in rows2b if r["status"] == "ok"]
    lats = sorted(set(r["wan_latency_ms"] for r in ok))
    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in ("fcfs", "sjf", "min_finish"):
        data = [(lat, statistics.mean([r["makespan_seconds"] for r in ok if r["wan_latency_ms"] == lat and r["policy"] == policy])) for lat in lats]
        xs, ys = zip(*data)
        ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
    ax.set_xlabel("WAN latency (ms)")
    ax.set_ylabel("Mean makespan (seconds)")
    ax.set_title("Figure 5 (descriptive): Makespan vs WAN Latency\n(bandwidth fixed at 100Mbps, Config C_constrained, 25 workloads)")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "figure5_makespan_vs_latency")


def figures_7_8(rows3):
    ok = [r for r in rows3 if r["status"] == "ok"]
    delays = sorted(set(r["observation_delay_seconds"] for r in ok))

    fig, ax = plt.subplots(figsize=(6, 4))
    means = [statistics.mean([r["makespan_seconds"] for r in ok if r["observation_delay_seconds"] == d]) for d in delays]
    stds = [statistics.stdev([r["makespan_seconds"] for r in ok if r["observation_delay_seconds"] == d]) for d in delays]
    ax.errorbar(delays, means, yerr=stds, marker="o", color=COLORS["min_finish"], capsize=4)
    ax.set_xlabel("Observation refresh interval (seconds)")
    ax.set_ylabel("Mean makespan across 25 workloads (seconds)")
    ax.set_title("Figure 7 (descriptive): Makespan vs Observation Refresh Interval\n(min_finish criterion; delay=0 is the fresh-observation reference)")
    ax.grid(alpha=0.3)
    save_fig(fig, "figure7_makespan_vs_observation_delay")

    fig, ax = plt.subplots(figsize=(6, 4))
    norm_means = []
    for d in delays:
        vals = [r["normalized_makespan_vs_zero_delay"] for r in ok
                if r["observation_delay_seconds"] == d and r["normalized_makespan_vs_zero_delay"] not in ("", None)]
        norm_means.append(statistics.mean(vals) if vals else None)
    ax.plot(delays, norm_means, marker="o", color=COLORS["min_finish"])
    ax.axhline(1.0, color="gray", linestyle="--", label="delay = 0 reference (1.0)")
    ax.set_xlabel("Observation refresh interval (seconds)")
    ax.set_ylabel("Mean normalized makespan (vs same workload at delay=0)")
    ax.set_title("Figure 8 (descriptive): Normalized Makespan vs Observation Refresh Interval")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "figure8_normalized_makespan_vs_observation_delay")


def figure9_utilization(rows1):
    # node_utilization per-node dicts are not flattened into task1 CSV; use
    # completion_rate / placement counts as the supported utilization proxy
    # (active resource usage was already reported as node_utilization in
    # Phase 4's pilot_results.csv; here we report the comparable edge/cloud
    # task-count based load distribution, which IS directly available here).
    ok = [r for r in rows1 if r["status"] == "ok"]
    configs = ["A_generous", "B_intermediate", "C_constrained"]
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.35
    edge_counts = [statistics.mean([r["edge_task_count"] for r in ok if r["config_id"] == c]) for c in configs]
    cloud_counts = [statistics.mean([r["cloud_task_count"] for r in ok if r["config_id"] == c]) for c in configs]
    xs = range(len(configs))
    ax.bar([x - width / 2 for x in xs], edge_counts, width, label="Mean tasks on Edge", color="#2ca02c")
    ax.bar([x + width / 2 for x in xs], cloud_counts, width, label="Mean tasks on Cloud", color="#1f77b4")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(configs)
    ax.set_ylabel("Mean task count per run")
    ax.set_title("Figure 9 (descriptive): Edge/Cloud Task Count by Resource Configuration\n"
                 "(per-node CPU/memory utilization fractions are reported in Phase 4 pilot_results.csv; "
                 "not re-flattened here)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "figure9_edge_cloud_task_count")


def figure10_runtime(rows1, rows4):
    fig, ax = plt.subplots(figsize=(6, 4))
    ok1 = [r for r in rows1 if r["status"] == "ok" and r["config_id"] == "A_generous"]
    ok4 = [r for r in rows4 if r["status"] == "ok"]
    for policy in ("fcfs", "sjf", "min_finish"):
        data = defaultdict(list)
        for r in ok1:
            if r["policy"] == policy:
                data[r["task_count"]].append(r["simulation_wall_clock_seconds"])
        for r in ok4:
            if r["policy"] == policy:
                data[r["task_count"]].append(r["simulation_wall_clock_seconds"])
        points = sorted((size, statistics.mean(vals)) for size, vals in data.items())
        xs, ys = zip(*points)
        ax.plot(xs, [y * 1000 for y in ys], marker="o", label=policy, color=COLORS[policy])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of tasks (log scale)")
    ax.set_ylabel("Mean simulation wall-clock runtime (ms, log scale)")
    ax.set_title("Figure 10 (descriptive): Simulator Wall-Clock Runtime vs Workflow Size\n"
                 "(10-50: mean of 5 overlapping workloads; 100/500/1000/4729: single workload each)")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    save_fig(fig, "figure10_runtime_vs_size")


def figure11_scalability_makespan(rows4):
    ok = [r for r in rows4 if r["status"] == "ok"]
    sizes = sorted(set(r["task_count"] for r in ok))
    fig, ax = plt.subplots(figsize=(6, 4))
    for policy in ("fcfs", "sjf", "min_finish"):
        data = sorted((size, [r["makespan_seconds"] for r in ok if r["task_count"] == size and r["policy"] == policy][0])
                       for size in sizes
                       if any(r["task_count"] == size and r["policy"] == policy for r in ok))
        xs, ys = zip(*data)
        ax.plot(xs, ys, marker="o", label=policy, color=COLORS[policy])
    ax.set_xscale("log")
    ax.set_xlabel("Number of tasks (log scale)")
    ax.set_ylabel("Makespan (seconds)")
    ax.set_title("Figure 11 (descriptive, single workload per size - NOT a statistical sample):\n"
                 "Makespan vs Workflow Size for the Scalability Experiment")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    save_fig(fig, "figure11_scalability_makespan_vs_size")


def write_aggregates(rows1, rows2a, rows2b, rows3, rows4):
    def agg(rows, group_keys, out_path):
        groups = defaultdict(list)
        for r in rows:
            if r["status"] != "ok":
                continue
            key = tuple(r[k] for k in group_keys)
            groups[key].append(r["makespan_seconds"])
        out = []
        for key, vals in sorted(groups.items()):
            row = dict(zip(group_keys, key))
            row.update({
                "n": len(vals), "mean_makespan": statistics.mean(vals),
                "median_makespan": statistics.median(vals),
                "stdev_makespan": statistics.stdev(vals) if len(vals) > 1 else 0.0,
                "min_makespan": min(vals), "max_makespan": max(vals),
            })
            out.append(row)
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
            writer.writeheader()
            writer.writerows(out)

    agg(rows1, ["config_id", "task_count", "policy"], RESULTS_DIR / "task1_aggregated.csv")
    agg(rows2a, ["wan_bandwidth_mbps", "policy"], RESULTS_DIR / "task2a_aggregated.csv")
    agg(rows2b, ["wan_latency_ms", "policy"], RESULTS_DIR / "task2b_aggregated.csv")
    agg(rows3, ["observation_delay_seconds", "policy"], RESULTS_DIR / "task3_aggregated.csv")
    agg(rows4, ["task_count", "policy"], RESULTS_DIR / "task4_aggregated.csv")


def main():
    rows1 = load("task1_resource_pressure.csv", NUM_FIELDS_1)
    rows2a = load("task2a_bandwidth_sensitivity.csv", NUM_FIELDS_1 + ["wan_bandwidth_mbps", "wan_bandwidth_bytes_per_second", "wan_latency_seconds"])
    rows2b = load("task2b_latency_sensitivity.csv", NUM_FIELDS_1 + ["wan_bandwidth_mbps", "wan_bandwidth_bytes_per_second", "wan_latency_seconds", "wan_latency_ms"])
    rows3 = load("task3_observation_delay.csv", NUM_FIELDS_1 + ["observation_delay_seconds", "normalized_makespan_vs_zero_delay"])
    rows4 = load("task4_scalability.csv", NUM_FIELDS_1)

    figures_1_2_3(rows1)
    figure4_5_bandwidth(rows2a)
    figure5_latency(rows2b)
    figures_7_8(rows3)
    figure9_utilization(rows1)
    figure10_runtime(rows1, rows4)
    figure11_scalability_makespan(rows4)

    write_aggregates(rows1, rows2a, rows2b, rows3, rows4)
    print(f"Figures written to {FIGURES_DIR}")
    print("Aggregated stats written: task1/2a/2b/3/4_aggregated.csv")


if __name__ == "__main__":
    main()
