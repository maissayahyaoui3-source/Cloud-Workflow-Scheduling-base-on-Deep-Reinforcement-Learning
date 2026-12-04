"""Summarize already-produced Phase 10 case data without altering Phase 9."""
import csv
import argparse
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path("results/phase10_diagnostics")


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    path = ROOT / name
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    episodes = read("phase9_episodes.csv")
    groups = defaultdict(list)
    for r in episodes:
        stage = r["workload"].split("-")[0]
        groups[(r["seed"], stage, r["topology"], r["task_count"])].append(r)
    summary = []
    for (seed, stage, topology, size), rows in sorted(groups.items()):
        record = {"seed": seed, "stage": stage, "topology": topology,
                  "size": size, "episodes": len(rows),
                  "completed": sum(r["completed"] == "True" for r in rows)}
        for field in ("episode_reward", "makespan", "policy_loss", "value_loss", "entropy", "grad_norm"):
            record["mean_" + field] = statistics.mean(float(r[field]) for r in rows)
        summary.append(record)
    write("phase9_by_size_topology.csv", summary)

    rows = read("development_per_case.csv")
    reference = {(r["workload"], r["delay"]): float(r["makespan"]) for r in rows
                 if r["policy"] == "independent_fcfs_min_finish" and r["completed"] == "True"}
    grouped = defaultdict(list)
    for r in rows:
        if r["policy"].startswith("ppo_") and r["completed"] == "True":
            grouped[(r["policy"], r["source"], r["topology"], r["size"], r["delay"])].append(
                float(r["makespan"]) - reference[(r["workload"], r["delay"])]
            )
    paired = [{"policy": k[0], "source": k[1], "topology": k[2], "size": k[3],
               "delay": k[4], "paired_cases": len(v), "mean_difference_seconds": statistics.mean(v)}
              for k, v in sorted(grouped.items())]
    write("development_paired_vs_independent_fcfs.csv", paired)
    print("Wrote grouped historical and paired development CSV files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT)
    ROOT = parser.parse_args().output
    main()
