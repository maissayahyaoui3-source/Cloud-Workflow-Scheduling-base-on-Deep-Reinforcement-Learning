"""Phase 9, Task 9/11 -- post-training analysis, CSV export and learning-curve
figures for the full PPO training campaign (results/ppo_training/).

Produces, from the ACTUAL logged training/validation data only (no
fabricated or smoothed values):

  - results/ppo_training/analysis/training_episodes.csv   (per-episode, all seeds)
  - results/ppo_training/analysis/validation_checkpoints.csv (per-checkpoint, all seeds)
  - results/ppo_training/analysis/convergence_by_stage.csv (per-seed x per-stage aggregates)
  - results/ppo_training/analysis/failed_or_truncated_episodes.csv
  - results/ppo_training/figures/*.png (8 required learning-curve figures)
  - results/ppo_training/analysis/training_report_data.json (consolidated numbers
    used by the written scientific report, so every number in the report is
    traceable to this file)
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_ROOT = Path("results/ppo_training")
ANALYSIS_DIR = RESULTS_ROOT / "analysis"
FIGURES_DIR = RESULTS_ROOT / "figures"
SEEDS = [1234, 2345, 3456]

# Curriculum stage boundaries (episode indices, 0-based, inclusive start / exclusive end)
# From configs/ppo_full_training.json: stage1=200, stage2=300, stage3=500
STAGE_BOUNDARIES = [("stage1", 0, 200), ("stage2", 200, 500), ("stage3", 500, 1000)]


def _stage_of(episode_index: int) -> str:
    for name, lo, hi in STAGE_BOUNDARIES:
        if lo <= episode_index < hi:
            return name
    return "unknown"


def load_all():
    data = {}
    for seed in SEEDS:
        seed_dir = RESULTS_ROOT / f"seed_{seed}"
        training_log = json.loads((seed_dir / "training_log.json").read_text())
        validation_log = json.loads((seed_dir / "validation_log.json").read_text())
        run_metadata = json.loads((seed_dir / "run_metadata.json").read_text())
        data[seed] = {"training": training_log, "validation": validation_log, "metadata": run_metadata}
    baseline = json.loads((RESULTS_ROOT / "baseline_validation.json").read_text())
    return data, baseline


def export_training_episodes_csv(data):
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANALYSIS_DIR / "training_episodes.csv"
    fieldnames = ["seed", "episode", "stage", "workload", "task_count", "observation_delay",
                  "makespan", "completed", "completed_tasks", "task_count_env", "episode_reward",
                  "policy_loss", "value_loss", "entropy", "grad_norm"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seed in SEEDS:
            for row in data[seed]["training"]:
                out = {"seed": seed, "stage": _stage_of(row["episode"])}
                out.update({k: row[k] for k in fieldnames if k in row})
                writer.writerow(out)
    return path


def export_validation_checkpoints_csv(data):
    path = ANALYSIS_DIR / "validation_checkpoints.csv"
    fieldnames = ["seed", "after_episode", "stage", "n_workloads", "n_completed",
                  "completion_rate", "mean_makespan_completed"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seed in SEEDS:
            for entry in data[seed]["validation"]:
                s = entry["summary"]
                writer.writerow({
                    "seed": seed, "after_episode": entry["after_episode"],
                    "stage": _stage_of(entry["after_episode"]),
                    "n_workloads": s["n_workloads"], "n_completed": s["n_completed"],
                    "completion_rate": s["completion_rate"],
                    "mean_makespan_completed": s["mean_makespan_completed"],
                })
    return path


def export_convergence_by_stage_csv(data):
    path = ANALYSIS_DIR / "convergence_by_stage.csv"
    fieldnames = ["seed", "stage", "n_episodes", "mean_task_count", "mean_makespan",
                  "mean_episode_reward", "mean_policy_loss", "mean_value_loss",
                  "mean_entropy", "mean_grad_norm", "completion_rate"]
    rows = []
    for seed in SEEDS:
        by_stage = {name: [] for name, _, _ in STAGE_BOUNDARIES}
        for row in data[seed]["training"]:
            by_stage[_stage_of(row["episode"])].append(row)
        for stage, rows_in_stage in by_stage.items():
            if not rows_in_stage:
                continue
            n = len(rows_in_stage)
            rows.append({
                "seed": seed, "stage": stage, "n_episodes": n,
                "mean_task_count": sum(r["task_count"] for r in rows_in_stage) / n,
                "mean_makespan": sum(r["makespan"] for r in rows_in_stage) / n,
                "mean_episode_reward": sum(r["episode_reward"] for r in rows_in_stage) / n,
                "mean_policy_loss": sum(r["policy_loss"] for r in rows_in_stage) / n,
                "mean_value_loss": sum(r["value_loss"] for r in rows_in_stage) / n,
                "mean_entropy": sum(r["entropy"] for r in rows_in_stage) / n,
                "mean_grad_norm": sum(r["grad_norm"] for r in rows_in_stage) / n,
                "completion_rate": sum(1 for r in rows_in_stage if r["completed"]) / n,
            })
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def export_failed_or_truncated_csv(data):
    path = ANALYSIS_DIR / "failed_or_truncated_episodes.csv"
    fieldnames = ["seed", "episode", "stage", "workload", "task_count",
                  "completed_tasks", "task_count_env", "makespan", "episode_reward"]
    rows = []
    for seed in SEEDS:
        for row in data[seed]["training"]:
            if not row["completed"]:
                rows.append({
                    "seed": seed, "episode": row["episode"], "stage": _stage_of(row["episode"]),
                    "workload": row["workload"], "task_count": row["task_count"],
                    "completed_tasks": row["completed_tasks"], "task_count_env": row["task_count_env"],
                    "makespan": row["makespan"], "episode_reward": row["episode_reward"],
                })
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def _moving_average(values, window=25):
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(sum(values[lo:i + 1]) / (i - lo + 1))
    return out


def make_figures(data, baseline, stage_rows):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    colors = {1234: "tab:blue", 2345: "tab:orange", 3456: "tab:green"}

    # 1. Episode return during training (raw + moving average), per seed.
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        rewards = [r["episode_reward"] for r in data[seed]["training"]]
        ax.plot(rewards, color=colors[seed], alpha=0.15)
        ax.plot(_moving_average(rewards), color=colors[seed], label=f"seed {seed} (25-ep MA)")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode return (raw reward sum = -makespan)")
    ax.set_title("Episode return during training (dashed lines = curriculum stage change)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_episode_return.png", dpi=150)
    plt.close(fig)

    # 2. Episode makespan during training.
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        makespans = [r["makespan"] for r in data[seed]["training"]]
        ax.plot(makespans, color=colors[seed], alpha=0.15)
        ax.plot(_moving_average(makespans), color=colors[seed], label=f"seed {seed} (25-ep MA)")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Episode makespan (seconds, raw training workload)")
    ax.set_title("Training makespan (NOT comparable across stages: workflow size/difficulty changes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_episode_makespan.png", dpi=150)
    plt.close(fig)

    # 3. Validation makespan vs training progress (fixed validation set -> comparable).
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        xs = [e["after_episode"] for e in data[seed]["validation"]]
        ys = [e["summary"]["mean_makespan_completed"] for e in data[seed]["validation"]]
        ax.plot(xs, ys, marker="o", color=colors[seed], label=f"seed {seed}")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Mean validation makespan (fixed 55-workload set, deterministic policy)")
    ax.set_title("Validation makespan vs. training progress (genuine policy-improvement signal)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_validation_makespan.png", dpi=150)
    plt.close(fig)

    # 4. Normalized validation makespan relative to baselines (best heuristic = independent_fcfs_min_finish).
    best_baseline_name = min(
        baseline["results"], key=lambda k: baseline["results"][k]["summary"]["mean_makespan_completed"]
    )
    best_baseline_makespan = baseline["results"][best_baseline_name]["summary"]["mean_makespan_completed"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        xs = [e["after_episode"] for e in data[seed]["validation"]]
        ys = [e["summary"]["mean_makespan_completed"] / best_baseline_makespan for e in data[seed]["validation"]]
        ax.plot(xs, ys, marker="o", color=colors[seed], label=f"seed {seed}")
    ax.axhline(1.0, color="black", linestyle=":", label=f"best baseline ({best_baseline_name}) = 1.0")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"PPO validation makespan / {best_baseline_name} makespan")
    ax.set_title("Normalized validation makespan relative to best baseline (<1.0 = PPO better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_normalized_validation_vs_baseline.png", dpi=150)
    plt.close(fig)

    # 5. Policy and value loss diagnostics.
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for seed in SEEDS:
        pl = [r["policy_loss"] for r in data[seed]["training"]]
        vl = [r["value_loss"] for r in data[seed]["training"]]
        axes[0].plot(_moving_average(pl), color=colors[seed], label=f"seed {seed}")
        axes[1].plot(_moving_average(vl), color=colors[seed], label=f"seed {seed}")
    axes[0].set_ylabel("Policy (actor) loss, 25-ep MA")
    axes[1].set_ylabel("Value (critic) loss, 25-ep MA")
    axes[1].set_xlabel("Training episode")
    axes[0].set_title("PPO loss diagnostics")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_loss_diagnostics.png", dpi=150)
    plt.close(fig)

    # 6. Entropy evolution.
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        ent = [r["entropy"] for r in data[seed]["training"]]
        ax.plot(_moving_average(ent), color=colors[seed], label=f"seed {seed}")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Policy entropy (nats), 25-ep MA")
    ax.set_title("Entropy evolution during training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_entropy.png", dpi=150)
    plt.close(fig)

    # 7. Completion rate during training.
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        comp = [1.0 if r["completed"] else 0.0 for r in data[seed]["training"]]
        ax.plot(_moving_average(comp, window=50), color=colors[seed], label=f"seed {seed} (50-ep MA)")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Completion rate")
    ax.set_title("Episode completion rate during training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_completion_rate.png", dpi=150)
    plt.close(fig)

    # 8. Learning curves across independent seeds (grad norm, as an additional cross-seed diagnostic).
    fig, ax = plt.subplots(figsize=(8, 5))
    for seed in SEEDS:
        gn = [r["grad_norm"] for r in data[seed]["training"]]
        ax.plot(_moving_average(gn), color=colors[seed], label=f"seed {seed}")
    for _, lo, _ in STAGE_BOUNDARIES[1:]:
        ax.axvline(lo, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Training episode")
    ax.set_ylabel("Gradient norm (pre-clip), 25-ep MA")
    ax.set_title("Gradient norm across independent training seeds")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "08_gradient_norm_cross_seed.png", dpi=150)
    plt.close(fig)

    return best_baseline_name, best_baseline_makespan


def main():
    data, baseline = load_all()
    training_csv = export_training_episodes_csv(data)
    validation_csv = export_validation_checkpoints_csv(data)
    stage_csv, stage_rows = export_convergence_by_stage_csv(data)
    failed_csv, failed_rows = export_failed_or_truncated_csv(data)
    best_baseline_name, best_baseline_makespan = make_figures(data, baseline, stage_rows)

    report_data = {
        "seeds": SEEDS,
        "stage_boundaries": STAGE_BOUNDARIES,
        "best_baseline_name": best_baseline_name,
        "best_baseline_makespan": best_baseline_makespan,
        "baseline_summaries": {k: v["summary"] for k, v in baseline["results"].items()},
        "per_seed": {},
        "failed_or_truncated_count": len(failed_rows),
    }
    for seed in SEEDS:
        md = data[seed]["metadata"]
        val = data[seed]["validation"]
        best_val_entry = min(
            (e for e in val if e["summary"]["mean_makespan_completed"] is not None),
            key=lambda e: e["summary"]["mean_makespan_completed"],
        )
        last_val_entry = val[-1]
        report_data["per_seed"][seed] = {
            "wall_clock_seconds": md["wall_clock_seconds"],
            "git_commit": md["git_commit"],
            "git_dirty": md["git_dirty"],
            "num_episodes": md["num_episodes"],
            "best_episode": md["best_episode"],
            "best_validation_mean_makespan": md["best_validation_mean_makespan"],
            "first_validation_mean_makespan": val[0]["summary"]["mean_makespan_completed"],
            "last_validation_mean_makespan": last_val_entry["summary"]["mean_makespan_completed"],
            "last_validation_completion_rate": last_val_entry["summary"]["completion_rate"],
            "source_hashes": md["source_hashes"],
        }
    (ANALYSIS_DIR / "training_report_data.json").write_text(json.dumps(report_data, indent=2, default=str))

    print(f"Wrote {training_csv}")
    print(f"Wrote {validation_csv}")
    print(f"Wrote {stage_csv}")
    print(f"Wrote {failed_csv} ({len(failed_rows)} failed/truncated training episodes found)")
    print(f"Wrote 8 figures to {FIGURES_DIR}")
    print(f"Wrote {ANALYSIS_DIR / 'training_report_data.json'}")


if __name__ == "__main__":
    main()
