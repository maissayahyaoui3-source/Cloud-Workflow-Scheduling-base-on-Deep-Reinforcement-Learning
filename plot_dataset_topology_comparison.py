"""Phase 9, dataset-preparation Task 5 -- DAG topology comparison figures.

Reads descriptionFiles/PHASE9_DATASET_STATISTICS.csv (produced by
validate_additional_datasets.py) and plots actual, measured structural
statistics across the three real WfCommons families now available
(Montage / Epigenomics / 1000Genome). No synthetic or fabricated data points
are used -- every marker corresponds to one real, imported execution
instance.
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STATS_CSV = Path("descriptionFiles/PHASE9_DATASET_STATISTICS.csv")
OUTPUT_DIR = Path("results/dataset_preparation/figures")

FAMILY_COLORS = {
    "montage": "tab:blue",
    "epigenomics": "tab:orange",
    "1000genome": "tab:green",
}


def main():
    rows = list(csv.DictReader(STATS_CSV.open(encoding="utf-8")))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: DAG depth vs. task count.
    fig, ax = plt.subplots(figsize=(6, 5))
    for family, color in FAMILY_COLORS.items():
        pts = [(float(r["imported_task_count"]), float(r["dag_depth"])) for r in rows if r["family"] == family]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, label=family, color=color, s=60)
    ax.set_xlabel("Task count (imported, measured)")
    ax.set_ylabel("DAG depth (measured)")
    ax.set_title("DAG depth vs. task count by workflow family")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "depth_vs_task_count.png", dpi=150)
    plt.close(fig)

    # Figure 2: max layer width vs. task count (parallelism proxy).
    fig, ax = plt.subplots(figsize=(6, 5))
    for family, color in FAMILY_COLORS.items():
        pts = [(float(r["imported_task_count"]), float(r["max_layer_width"])) for r in rows if r["family"] == family]
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, label=family, color=color, s=60)
    ax.set_xlabel("Task count (imported, measured)")
    ax.set_ylabel("Max layer width (measured)")
    ax.set_title("Workflow parallelism (max layer width) vs. task count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "width_vs_task_count.png", dpi=150)
    plt.close(fig)

    # Figure 3: max in/out-degree comparison (bar chart per instance).
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [r["label"] for r in rows]
    indeg = [float(r["max_in_degree"]) for r in rows]
    outdeg = [float(r["max_out_degree"]) for r in rows]
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], indeg, width=0.4, label="max in-degree")
    ax.bar([i + 0.2 for i in x], outdeg, width=0.4, label="max out-degree")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("Degree (measured)")
    ax.set_title("Maximum in/out-degree per execution instance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "degree_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 4: measured task duration mean +/- stdev, per instance.
    fig, ax = plt.subplots(figsize=(10, 5))
    means = [float(r["duration_mean_s"]) for r in rows]
    stdevs = [float(r["duration_stdev_s"]) for r in rows]
    colors = [FAMILY_COLORS.get(r["family"], "gray") for r in rows]
    ax.bar(range(len(labels)), means, color=colors, yerr=stdevs, capsize=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("Measured task runtime (seconds)")
    ax.set_title("Task runtime distribution (mean +/- stdev) per execution instance")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "runtime_distribution.png", dpi=150)
    plt.close(fig)

    print(f"Saved 4 figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
