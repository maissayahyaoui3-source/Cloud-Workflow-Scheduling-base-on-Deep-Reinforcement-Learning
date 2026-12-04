"""Phase 7, Task 9 -- Figures for the observation/admission pilot experiment.

Generates at most 3 focused figures from
results/pegasus_observation_admission/observation_admission_results.csv.
Since 0 admission rejections occurred in the real campaign (see
run_metadata.json and the Phase 7 report: the current model only supports
pessimistic staleness, see validate_observation_admission_examples.py,
scenario 4), figure 2 (rejection rate) is replaced by a figure documenting
that zero-rejection outcome honestly rather than a fictitious curve.
"""

import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_CSV = Path("results/pegasus_observation_admission/observation_admission_results.csv")
FIG_DIR = Path("results/pegasus_observation_admission/figures")


def load_rows():
    with RESULTS_CSV.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def figure1_makespan_vs_delay(rows):
    delays = sorted({float(r["observation_delay"]) for r in rows})
    modes = ["legacy_intersection", "observed_only_admission"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for mode in modes:
        means = []
        for delay in delays:
            vals = [float(r["makespan"]) for r in rows
                    if r["observation_mode"] == mode and float(r["observation_delay"]) == delay]
            means.append(statistics.mean(vals))
        ax.plot(delays, means, marker="o", label=mode)
    ax.set_xlabel("Observation refresh interval (s)")
    ax.set_ylabel("Mean makespan (s)")
    ax.set_title("Makespan vs. Observation Delay (joint_min_finish, config C)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    save(fig, "figure1_makespan_vs_observation_delay")


def figure2_zero_rejection_summary(rows):
    delays = sorted({float(r["observation_delay"]) for r in rows})
    accepted = [sum(int(r["admissions_accepted"]) for r in rows
                     if r["observation_mode"] == "observed_only_admission"
                     and float(r["observation_delay"]) == d) for d in delays]
    rejected = [sum(int(r["admissions_rejected"]) for r in rows
                     if r["observation_mode"] == "observed_only_admission"
                     and float(r["observation_delay"]) == d) for d in delays]
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 1.0
    ax.bar([d - width / 4 for d in delays], accepted, width=width / 2, label="accepted")
    ax.bar([d + width / 4 for d in delays], rejected, width=width / 2, label="rejected")
    ax.set_xlabel("Observation refresh interval (s)")
    ax.set_ylabel("Admission decisions (observed_only_admission mode)")
    ax.set_title("Admission Outcomes vs. Observation Delay\n(0 rejections occurred: observed<=actual is an invariant, see report)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    save(fig, "figure2_admission_outcomes_vs_observation_delay")


def figure3_observation_behavior(rows):
    delays = sorted({float(r["observation_delay"]) for r in rows})
    fig, ax1 = plt.subplots(figsize=(6, 4))
    stale = [statistics.mean([float(r["stale_observation_decisions"]) for r in rows
                               if r["observation_mode"] == "legacy_intersection"
                               and float(r["observation_delay"]) == d]) for d in delays]
    wait = [statistics.mean([float(r["observation_wait_time"]) for r in rows
                              if r["observation_mode"] == "legacy_intersection"
                              and float(r["observation_delay"]) == d]) for d in delays]
    ax1.plot(delays, stale, marker="o", color="tab:blue", label="mean stale decisions")
    ax1.set_xlabel("Observation refresh interval (s)")
    ax1.set_ylabel("Mean stale observation decisions", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(delays, wait, marker="s", color="tab:red", label="mean observation wait time (s)")
    ax2.set_ylabel("Mean observation wait time (s)", color="tab:red")
    ax1.set_title("Observation Staleness Behavior vs. Observation Delay")
    ax1.grid(True, alpha=0.3)
    save(fig, "figure3_observation_staleness_behavior")


def main():
    rows = load_rows()
    figure1_makespan_vs_delay(rows)
    figure2_zero_rejection_summary(rows)
    figure3_observation_behavior(rows)
    print(f"Figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
