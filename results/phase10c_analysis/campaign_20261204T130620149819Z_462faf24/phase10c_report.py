"""Post-execution verification and figures; never imports held-out loaders."""

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


ARMS = ("A_control", "B_mixed", "C_decay")
SEEDS = (1234, 2345, 3456)
COLORS = {"A_control": "#0072B2", "B_mixed": "#D55E00", "C_decay": "#009E73"}
METRICS = (
    "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
    "grad_norm", "learning_rate",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)


def save_csv(path, rows):
    with Path(path).open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    return {
        "mean": statistics.mean(values),
        "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "minimum": min(values), "maximum": max(values),
    }


def comparisons(actual, reference):
    keyed = {(row["fingerprint"], float(row["delay"])): row for row in reference}
    assert len(keyed) == len(reference) == len(actual)
    assert all(row["completed"] and keyed[(row["fingerprint"], float(row["delay"]))]["completed"]
               for row in actual)
    scores = [row["makespan"] for row in actual]
    bases = [keyed[(row["fingerprint"], float(row["delay"]))]["makespan"] for row in actual]
    return {
        "ratio_of_aggregate_means_improvement_percent":
            100 * (1 - statistics.mean(scores) / statistics.mean(bases)),
        "mean_per_workload_relative_improvement_percent":
            statistics.mean(100 * (1 - score / base) for score, base in zip(scores, bases)),
        "cases": len(actual),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(root))
    from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
    from rl.experiment_provenance import CampaignGuard
    from rl.phase10_validation import load_corrected_workloads
    from rl.ppo_agent import PPOAgent
    from rl.workload_provider import reference_nodes
    from run_phase10_ablations import _evaluate_policy, _ppo_action, _rank

    campaign = (root / args.campaign).resolve()
    state = read(campaign / "campaign_state.json")
    preflight = read(args.preflight)
    assert state["stage"] == "completed", "Campaign has not completed"
    initial = state["pre_campaign"]
    assert initial["git_commit"] == preflight["commit"]
    assert initial["working_tree_clean"] and initial["git_status_porcelain"] == ""
    probe = CampaignGuard.__new__(CampaignGuard)
    probe.root = root
    current = probe.snapshot()
    for key in ("git_commit", "source_sha256", "configuration_sha256"):
        assert current[key] == initial[key], key
    ledger = state["output_sha256_before_state_write"]
    state_name = (campaign / "campaign_state.json").relative_to(root).as_posix()
    checked = 0
    for name, expected in ledger.items():
        if name == state_name:
            continue
        assert digest(root / name) == expected, name
        checked += 1
    for entry in current["changes"]:
        assert entry["status"] == "??", entry
        assert entry["path"] in ledger or entry["path"] == state_name, entry
    for name, expected in preflight["historical_results_sha256"].items():
        assert digest(root / name) == expected, name
    manifest = read(root / "configs" / "phase10_validation_corrected.json")
    expected_cases = {(row["fingerprint"], float(delay)) for row in manifest["workloads"]
                      for delay in manifest["observation_delays_seconds"]}
    assert len(expected_cases) == 96
    directories = [root / name for name in state["completed_runs"]]
    assert len(directories) == 9
    run_data = {}
    integrity = []
    episode_rows = []
    replay_rows = []
    workloads, _ = load_corrected_workloads()
    nodes, links = reference_nodes()
    for directory in directories:
        summary = read(directory / "run_summary.json")
        metadata = read(directory / "pre_execution_metadata.json")
        training = read(directory / "training_log.json")
        validation = read(directory / "validation_log.json")
        training_manifest = read(directory / "training_workloads.json")
        identity = (summary["experiment"], summary["seed"])
        assert identity not in run_data
        assert metadata["pre_campaign"] == initial
        for snapshot in (metadata["pre_run"], summary["post_run"]):
            for key in ("git_commit", "source_sha256", "configuration_sha256"):
                assert snapshot[key] == initial[key], (identity, key)
        assert metadata["working_tree_clean_before_execution"] == (
            not bool(metadata["git_status_porcelain_before_execution"].strip()))
        assert digest(directory / "training_workloads.json") == metadata["training_workload_manifest"]["sha256"]
        assert digest(root / metadata["validation_manifest"]["path"]) == metadata["validation_manifest"]["sha256"]
        assert len(training) == len(training_manifest) == summary["episodes_executed"] == 1000
        assert [row["episode"] for row in training] == list(range(1, 1001))
        assert [row["after_episode"] for row in validation] == list(range(25, 1001, 25))
        transitions = 0
        for row, item in zip(training, training_manifest):
            assert row["workflow_fingerprint"] == item["workflow_fingerprint"]
            assert row["workflow_size"] == item["workflow_size"]
            assert row["observation_delay_seconds"] == item["observation_delay_seconds"]
            assert row["workflow_fingerprint"] not in {case[0] for case in expected_cases}
            update = row["update"]
            assert row["ppo_update_performed"] and update is not None
            assert all(math.isfinite(value) for value in update.values())
            assert update["rollout_transitions"] == row["transitions"]
            assert update["complete_episodes"] == int(row["terminated"])
            expected_lr = (3e-4 + (3e-5 - 3e-4) * ((row["episode"] - 1) / 999)
                           if identity[0] == "C_decay" else 3e-4)
            assert math.isclose(update["learning_rate"], expected_lr, rel_tol=1e-12)
            assert 0 <= update["clip_fraction"] <= 1
            assert update["grad_norm"] >= 0
            transitions += row["transitions"]
            assert transitions == row["cumulative_environment_transitions"]
            episode_rows.append({
                "arm": identity[0], "seed": identity[1], "episode": row["episode"],
                "transitions": row["transitions"], "workflow_size": row["workflow_size"],
                "delay": row["observation_delay_seconds"], "makespan": row["makespan"],
                "raw_reward": row["raw_reward"], "terminated": row["terminated"],
                "truncated": row["truncated"], "failure_reason": row["failure_reason"],
                **{name: update[name] for name in METRICS},
            })
        assert transitions == summary["environment_transitions"]
        for checkpoint in validation:
            cases = checkpoint["per_case"]
            assert len(cases) == 96
            assert {(row["fingerprint"], float(row["delay"])) for row in cases} == expected_cases
            assert all(math.isfinite(row["makespan"]) for row in cases)
        for filename in ("best.pt", "last.pt"):
            checkpoint = torch.load(directory / filename, map_location="cpu", weights_only=True)
            def finite_tensors(value):
                if isinstance(value, torch.Tensor):
                    assert bool(torch.isfinite(value).all()), (identity, filename)
                elif isinstance(value, dict):
                    for child in value.values():
                        finite_tensors(child)
                elif isinstance(value, (list, tuple)):
                    for child in value:
                        finite_tensors(child)
            finite_tensors(checkpoint)
            recorded = (max(validation, key=lambda row: _rank(row["per_case"]))
                        if filename == "best.pt" else validation[-1])
            if filename == "best.pt":
                assert recorded["after_episode"] == summary["best_checkpoint_episode"]
            env = EdgeCloudSchedulingEnv(
                observation_mode="observed_only_admission", max_decisions=5000)
            agent = PPOAgent.load(str(directory / filename), seed=summary["seed"])
            replayed = _evaluate_policy(
                env, nodes, links, workloads, manifest["observation_delays_seconds"],
                _ppo_action(agent), f"ppo_{identity[0]}_seed_{identity[1]}",
            )
            assert replayed == recorded["per_case"], (identity, filename, "Replay differs")
            replay_rows.append({
                "arm": identity[0], "seed": identity[1], "checkpoint": filename,
                "episode": recorded["after_episode"], "cases": len(replayed),
                "exact_per_case_reproduction": True,
            })
        records = [row for entry in validation for row in entry["per_case"]]
        integrity.append({
            "arm": identity[0], "seed": identity[1], "episodes": len(training),
            "transitions": transitions, "ppo_updates": summary["ppo_updates"],
            "training_terminated": sum(row["terminated"] for row in training),
            "training_truncated": sum(row["truncated"] for row in training),
            "training_incomplete": sum(row["completion_rate"] < 1 for row in training),
            "training_failure_reasons": dict(Counter(str(row["failure_reason"]) for row in training
                                                     if row["failure_reason"] is not None)),
            "validation_checkpoints": len(validation), "validation_case_evaluations": len(records),
            "validation_terminated": sum(row["terminated"] for row in records),
            "validation_truncated": sum(row["truncated"] for row in records),
            "validation_incomplete": sum(not row["completed"] for row in records),
            "finite_update_diagnostics": True, "finite_checkpoint_tensors": True,
            "pre_run_working_tree_clean": metadata["working_tree_clean_before_execution"],
            "wall_clock_seconds": summary["wall_clock_seconds"],
        })
        run_data[identity] = {
            "directory": directory, "summary": summary, "training": training,
            "validation": validation, "manifest": training_manifest,
            "baselines": read(directory / "baseline_validation.json"),
        }
    assert set(run_data) == {(arm, seed) for arm in ARMS for seed in SEEDS}
    for seed in SEEDS:
        assert run_data[("A_control", seed)]["manifest"] == run_data[("C_decay", seed)]["manifest"]
    output = root / "results" / "phase10c_analysis" / campaign.name
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), output / "phase10c_report.py")
    shutil.copyfile(args.preflight, output / "preflight_verification.json")
    subprocess.run(
        [sys.executable, "-B", str(root / "analyze_phase10_ablations.py"),
         "--runs", *map(str, directories), "--output", str(output / "scientific_comparison.json")],
        cwd=root, check=True,
    )
    analysis = read(output / "scientific_comparison.json")
    heuristic = analysis["strongest_heuristic"]
    baseline = next(iter(run_data.values()))["baselines"][heuristic]["per_case"]
    baseline_mean = statistics.mean(row["makespan"] for row in baseline)
    diagnostic_summary = []
    performance = []
    subgroups = []
    for row in analysis["runs"]:
        arm, seed = row["experiment"], row["seed"]
        data = run_data[(arm, seed)]
        final = data["validation"][-1]["per_case"]
        control = run_data[("A_control", seed)]["validation"][-1]["per_case"]
        relative_baseline = comparisons(final, baseline)
        relative_control = comparisons(final, control)
        metric_row = {
            "arm": arm, "seed": seed, "best_checkpoint_episode": row["best_checkpoint_episode"],
            "best_mean_makespan": row["best"]["mean_makespan_completed"],
            "final_mean_makespan": row["final"]["mean_makespan_completed"],
            "median_final_nine_mean_makespan": row["median_final_nine_mean_makespan"],
            "best_to_final_degradation_seconds": row["best_to_final_degradation_seconds"],
            "best_to_final_degradation_percent": row["best_to_final_degradation_percent"],
            "heuristic_ratio_of_means_improvement_percent":
                relative_baseline["ratio_of_aggregate_means_improvement_percent"],
            "heuristic_mean_per_workload_relative_improvement_percent":
                relative_baseline["mean_per_workload_relative_improvement_percent"],
            "control_ratio_of_means_improvement_percent":
                relative_control["ratio_of_aggregate_means_improvement_percent"],
            "control_mean_per_workload_relative_improvement_percent":
                relative_control["mean_per_workload_relative_improvement_percent"],
            "training_completion_rate": row["training_completion_rate"],
            "training_truncation_rate": row["training_truncation_rate"],
            "validation_completion_rate": row["validation_all_checkpoints"]["completion_rate"],
            "validation_truncation_rate": row["validation_all_checkpoints"]["truncation_rate"],
            "environment_transitions": row["environment_transitions"],
            "wall_clock_seconds": row["wall_clock_seconds"],
        }
        diagnostics = {"arm": arm, "seed": seed}
        total_transitions = row["environment_transitions"]
        for name in METRICS:
            values = [entry["update"][name] for entry in data["training"]]
            diagnostics[name] = {
                **describe(values),
                "transition_weighted_mean": sum(
                    entry["update"][name] * entry["transitions"] for entry in data["training"]
                ) / total_transitions,
                "final_update": values[-1],
            }
            metric_row[name + "_update_mean"] = statistics.mean(values)
            metric_row[name + "_maximum"] = max(values)
        diagnostic_summary.append(diagnostics)
        performance.append(metric_row)
        for field in ("size", "delay", "topology", "source"):
            for value in sorted({str(entry[field]) for entry in final}):
                selected = [entry for entry in final if str(entry[field]) == value]
                matched = [entry for entry in baseline if str(entry[field]) == value]
                subgroups.append({
                    "arm": arm, "seed": seed, "group": field, "value": value,
                    "mean_makespan": statistics.mean(entry["makespan"] for entry in selected),
                    **comparisons(selected, matched),
                })
    cross_seed = {}
    for arm in ARMS:
        selected = [row for row in performance if row["arm"] == arm]
        cross_seed[arm] = {
            key: describe([row[key] for row in selected])
            for key in selected[0] if key not in ("arm", "seed")
        }
    save_json(output / "integrity_verification.json", {
        "campaign": str(campaign.relative_to(root)), "campaign_stage": state["stage"],
        "pre_campaign": initial, "post_campaign_before_analysis": current,
        "historical_results_verified": len(preflight["historical_results_sha256"]),
        "campaign_output_hashes_verified_excluding_self_referential_state": checked,
        "campaign_state_sha256": digest(campaign / "campaign_state.json"),
        "all_nine_runs_completed": True, "failed_runs": [], "runs": integrity,
        "total_episodes": sum(row["episodes"] for row in integrity),
        "total_transitions": sum(row["transitions"] for row in integrity),
        "sum_run_wall_clock_seconds": sum(row["wall_clock_seconds"] for row in integrity),
        "campaign_elapsed_wall_clock_seconds": (
            datetime.fromisoformat(state["captured_at_utc"])
            - datetime.fromisoformat(read(campaign / "campaign_metadata.json")["captured_at_utc"])
        ).total_seconds(),
        "campaign_started_at_utc": read(campaign / "campaign_metadata.json")["captured_at_utc"],
        "campaign_completed_at_utc": state["captured_at_utc"],
        "execution_command": (
            "python -B run_phase10_ablations.py --experiments A_control B_mixed C_decay "
            "--seeds 1234 2345 3456 --max-episodes 1000 --eval-frequency 25 --require-clean"
        ),
        "held_out_accessed": False,
    })
    save_json(output / "diagnostic_summary.json", diagnostic_summary)
    save_json(output / "checkpoint_reproduction.json", replay_rows)
    save_json(output / "cross_seed_all_metrics.json", cross_seed)
    save_csv(output / "per_agent_results.csv", performance)
    save_csv(output / "per_episode_diagnostics.csv", episode_rows)
    save_csv(output / "subgroup_results.csv", subgroups)
    figures = output / "figures"
    figures.mkdir()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "legend.fontsize": 8, "figure.dpi": 120,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    def export(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{suffix}", bbox_inches="tight")
        plt.close(fig)

    def seed_series(ax, arm, x, series, aggregate=True):
        for index, (seed, values) in enumerate(zip(SEEDS, series)):
            ax.plot(x, values, color=COLORS[arm], alpha=0.45, linewidth=0.65,
                    linestyle=("-", "--", ":")[index], label=f"Seed {seed}")
        if aggregate:
            values = np.asarray(series)
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(x, mean, color=COLORS[arm], linewidth=1.6, label="Seed mean")
            ax.fill_between(x, mean - std, mean + std, color=COLORS[arm], alpha=0.12,
                            label="Sample SD")
        ax.grid(alpha=0.2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True, sharey=True)
    for ax, arm in zip(axes, ARMS):
        seed_series(ax, arm, list(range(25, 1001, 25)), [
            [entry["summary"]["mean_makespan_completed"]
             for entry in run_data[(arm, seed)]["validation"]] for seed in SEEDS])
        ax.axhline(baseline_mean, color="black", linestyle="--", linewidth=1,
                   label="Strongest heuristic")
        ax.set(title=arm, xlabel="Training episodes")
    axes[0].set_ylabel("Fixed-validation mean makespan (s)")
    axes[-1].legend()
    export(fig, "01_fixed_validation_learning_curves")

    def summary_plot(ax, metric, ylabel, title):
        x = np.arange(3)
        for i, arm in enumerate(ARMS):
            values = [row[metric] for row in performance if row["arm"] == arm]
            mean, std = statistics.mean(values), statistics.stdev(values)
            ax.bar(i, mean, color=COLORS[arm], alpha=0.55, width=0.6)
            ax.errorbar(i, mean, yerr=std, color="black", capsize=4, fmt="none")
            for j, (seed, value) in enumerate(zip(SEEDS, values)):
                ax.scatter(i + (j-1)*0.13, value, color=COLORS[arm],
                           marker=("o", "s", "^")[j], edgecolor="black", linewidth=0.4,
                           label=f"Seed {seed}" if i == 0 else None, zorder=5)
        ax.set(xticks=x, xticklabels=ARMS, ylabel=ylabel, title=title)
        ax.grid(axis="y", alpha=0.2)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, metric, title in zip(axes, (
        "best_mean_makespan", "final_mean_makespan", "median_final_nine_mean_makespan"
    ), ("Best checkpoint", "Final checkpoint", "Final nine checkpoints: median")):
        summary_plot(ax, metric, "Mean makespan (s)", title)
        ax.axhline(baseline_mean, color="black", linestyle="--", linewidth=0.8)
    axes[0].legend()
    export(fig, "02_best_final_sustained")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    summary_plot(axes[0], "best_to_final_degradation_seconds", "Final - best (s)",
                 "Best-to-final degradation")
    summary_plot(axes[1], "best_to_final_degradation_percent", "Degradation (%)",
                 "Best-to-final relative degradation")
    axes[0].legend()
    export(fig, "03_best_to_final_degradation")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True, sharey=True)
    for ax, arm in zip(axes, ARMS):
        seed_series(ax, arm, range(1, 1001), [
            [row["update"]["learning_rate"] for row in run_data[(arm, seed)]["training"]]
            for seed in SEEDS])
        ax.set(title=arm, xlabel="Training episode / PPO update")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    axes[0].set_ylabel("Learning rate")
    axes[-1].legend()
    export(fig, "04_learning_rate")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for column, arm in enumerate(ARMS):
        for row_index, (metric, label) in enumerate((
            ("approx_kl", "Approximate KL divergence"), ("clip_fraction", "PPO clip fraction")
        )):
            ax = axes[row_index, column]
            seed_series(ax, arm, range(1, 1001), [
                [entry["update"][metric] for entry in run_data[(arm, seed)]["training"]]
                for seed in SEEDS])
            ax.set(title=arm if row_index == 0 else "", ylabel=label,
                   xlabel="Training episode / PPO update")
    axes[0, -1].legend()
    export(fig, "05_kl_and_clip_fraction")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, (
        "heuristic_ratio_of_means_improvement_percent",
        "heuristic_mean_per_workload_relative_improvement_percent",
    ), ("Ratio of aggregate means", "Mean per-workload relative improvement")):
        summary_plot(ax, metric, "Final improvement over strongest heuristic (%)", title)
        ax.axhline(0, color="black", linewidth=0.8)
    axes[0].legend()
    export(fig, "06_paired_vs_strongest_heuristic")

    for number, field, label in ((7, "size", "DAG size (tasks)"),
                                  (8, "delay", "Observation delay (s)")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        group_values = sorted({float(row["value"]) for row in subgroups if row["group"] == field})
        for arm in ARMS:
            means, deviations, improvements = [], [], []
            for value in group_values:
                selected = [row for row in subgroups if row["arm"] == arm
                            and row["group"] == field and float(row["value"]) == value]
                means.append(statistics.mean(row["mean_makespan"] for row in selected))
                deviations.append(statistics.stdev(row["mean_makespan"] for row in selected))
                improvements.append(statistics.mean(
                    row["ratio_of_aggregate_means_improvement_percent"] for row in selected))
            for seed_index, seed in enumerate(SEEDS):
                selected = sorted([row for row in subgroups if row["arm"] == arm
                                   and row["seed"] == seed and row["group"] == field],
                                  key=lambda row: float(row["value"]))
                axes[0].plot(group_values, [row["mean_makespan"] for row in selected],
                             color=COLORS[arm], alpha=0.3, linewidth=0.6,
                             linestyle=("-", "--", ":")[seed_index])
                axes[1].plot(group_values, [
                    row["ratio_of_aggregate_means_improvement_percent"] for row in selected
                ], color=COLORS[arm], alpha=0.3, linewidth=0.6,
                    linestyle=("-", "--", ":")[seed_index])
            axes[0].errorbar(group_values, means, yerr=deviations,
                             color=COLORS[arm], marker="o", capsize=3, label=arm)
            axes[1].plot(group_values, improvements, color=COLORS[arm], marker="o", label=arm)
        for ax in axes:
            ax.set_xlabel(label)
            ax.set_xticks(group_values)
            ax.grid(alpha=0.2)
        axes[0].set_ylabel("Final mean makespan (s)")
        axes[1].set_ylabel("Final improvement over strongest heuristic (%)")
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].legend()
        export(fig, f"{number:02d}_performance_by_{field}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for seed_index, seed in enumerate(SEEDS):
        final = [next(row["final_mean_makespan"] for row in performance
                      if row["arm"] == arm and row["seed"] == seed) for arm in ARMS]
        sustained = [next(row["median_final_nine_mean_makespan"] for row in performance
                          if row["arm"] == arm and row["seed"] == seed) for arm in ARMS]
        for ax, values in zip(axes, (final, sustained)):
            ax.plot(range(3), values, marker=("o", "s", "^")[seed_index],
                    linewidth=1, label=f"Seed {seed}")
    for ax, title in zip(axes, ("Paired-seed final performance", "Paired-seed sustained performance")):
        ax.set(xticks=range(3), xticklabels=ARMS, title=title, ylabel="Mean makespan (s)")
        ax.grid(alpha=0.2)
        ax.axhline(baseline_mean, color="black", linestyle="--", linewidth=0.8)
    axes[1].legend()
    export(fig, "09_cross_seed_variability")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for column, arm in enumerate(ARMS):
        for row_index, metric in enumerate(("entropy", "grad_norm")):
            ax = axes[row_index, column]
            seed_series(ax, arm, range(1, 1001), [
                [entry["update"][metric] for entry in run_data[(arm, seed)]["training"]]
                for seed in SEEDS])
            ax.set(title=arm if row_index == 0 else "", ylabel=(
                "Policy entropy" if metric == "entropy" else "Gradient norm before clipping"),
                   xlabel="Training episode / PPO update")
    axes[0, -1].legend()
    export(fig, "10_entropy_and_gradient_norm")
    integrity_report = read(output / "integrity_verification.json")
    screening = analysis["paired_vs_A_control"]
    eligible = [
        arm for arm in ("B_mixed", "C_decay")
        if screening[arm]["screening_pass"] is True
        and screening[arm]["sustained_performance_pass"] is True
    ]
    recommended = min(
        eligible, key=lambda arm: cross_seed[arm]["median_final_nine_mean_makespan"]["mean"]
    ) if eligible else None
    report = [
        "# Phase 10C - Rapport de campagne controlee",
        "",
        "**PASS execution et integrite** : neuf runs termines; aucun run relance,",
        "aucun resultat defavorable exclu. La reussite technique ne signifie pas",
        "que les interventions satisfont les criteres scientifiques.",
        "",
        f"Commit source : `{initial['git_commit']}`.",
        f"Campagne : `{campaign.relative_to(root)}`.",
        "",
        "## Commandes effectivement executees",
        "",
        "```powershell",
        integrity_report["execution_command"],
        "python -B analyze_phase10_ablations.py --runs "
        + " ".join(str(directory.relative_to(root)) for directory in directories)
        + " --output " + str((output / "scientific_comparison.json").relative_to(root)),
        "```",
        "",
        "La verification et les figures sont reproductibles avec le script",
        "`phase10c_report.py` fourni dans ce dossier. Il exige un nouveau",
        "repertoire de sortie, refuse tout ecrasement et ne lit aucun held-out.",
        "",
        "## Integrite et volumes",
        "",
        "- Statut Git pre-campagne : chaine vide; working tree propre.",
        "- Commit et hashes source/configuration inchanges dans les neuf runs.",
        f"- {integrity_report['historical_results_verified']} fichiers historiques verifies par SHA-256.",
        f"- {checked} hashes de fichiers produits verifies; hash actuel du state conserve separement.",
        "- Le state contient le ledger avant sa propre reecriture, pas un autohash impossible.",
        "- Les statuts Git bruts pre/post sont dans `integrity_verification.json`.",
        "- Le statut post-campagne inclut legitimement les outputs non suivis.",
        "- 32 workflows development uniques, 96 cas fixes, 40 checkpoints par run.",
        "- Aucun fingerprint training partage avec la grille development dans les neuf manifestes.",
        "- Aucun acces aux neuf instances scientifiques held-out; pas de Phase 10D.",
        f"- Episodes : {sum(row['episodes'] for row in integrity)}; transitions : "
        f"{sum(row['transitions'] for row in integrity)}.",
        f"- Terminated training : {sum(row['training_terminated'] for row in integrity)}; "
        f"truncated : {sum(row['training_truncated'] for row in integrity)}; "
        f"incomplete : {sum(row['training_incomplete'] for row in integrity)}.",
        f"- Evaluations de cas validation : {sum(row['validation_case_evaluations'] for row in integrity)}; "
        f"truncated : {sum(row['validation_truncated'] for row in integrity)}; "
        f"incomplete : {sum(row['validation_incomplete'] for row in integrity)}.",
        "- Losses, diagnostics et tensors des 18 checkpoints best/last finis.",
        "- Les 18 checkpoints best/last reproduisent exactement leurs 96 cas",
        "  development en evaluation deterministe (1728 cas verifies).",
        "",
        "## Resultats des neuf agents",
        "",
        f"Strongest heuristic : `{heuristic}`, mean makespan {baseline_mean:.6f} s.",
        "Best et final utilisent le completion-first ranking. Sustained est la",
        "mediane des neuf moyennes de validation aux episodes 800,825,...,1000.",
        "Les colonnes H% et A% sont des ratios de moyennes agregees, avec",
        "amelioration positive. Les moyennes des ratios par workload sont",
        "presentees dans une table distincte : elles ne sont pas interchangeables.",
        "",
        "| Arm | Seed | Best episode | Best s | Final s | Sustained s | Degradation % | H % | A % | Transitions | Runtime s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in performance:
        report.append(
            f"| {row['arm']} | {row['seed']} | {row['best_checkpoint_episode']} | "
            f"{row['best_mean_makespan']:.6f} | {row['final_mean_makespan']:.6f} | "
            f"{row['median_final_nine_mean_makespan']:.6f} | "
            f"{row['best_to_final_degradation_percent']:.3f} | "
            f"{row['heuristic_ratio_of_means_improvement_percent']:.3f} | "
            f"{row['control_ratio_of_means_improvement_percent']:.3f} | "
            f"{row['environment_transitions']} | {row['wall_clock_seconds']:.3f} |"
        )
    report.extend([
        "",
        "| Arm | Seed | H ratio of means % | H mean workload relative % | A ratio of means % | A mean workload relative % |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in performance:
        report.append(
            f"| {row['arm']} | {row['seed']} | "
            f"{row['heuristic_ratio_of_means_improvement_percent']:.3f} | "
            f"{row['heuristic_mean_per_workload_relative_improvement_percent']:.3f} | "
            f"{row['control_ratio_of_means_improvement_percent']:.3f} | "
            f"{row['control_mean_per_workload_relative_improvement_percent']:.3f} |"
        )
    report.extend([
        "", "## Diagnostics PPO enregistres", "",
        "Moyennes arithmetiques par update; les maximums grad_norm sont avant",
        "gradient clipping. Les moyennes ponderees par transitions ainsi que",
        "les minima, maxima et dernieres valeurs figurent dans `diagnostic_summary.json`.",
        "Les 9000 lignes brutes, sans smoothing, figurent dans `per_episode_diagnostics.csv`.",
        "",
        "| Arm | Seed | Approx KL mean | Clip fraction mean | Entropy mean | Grad norm mean | Grad norm max |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in performance:
        report.append(
            f"| {row['arm']} | {row['seed']} | {row['approx_kl_update_mean']:.8f} | "
            f"{row['clip_fraction_update_mean']:.6f} | {row['entropy_update_mean']:.6f} | "
            f"{row['grad_norm_update_mean']:.3f} | {row['grad_norm_maximum']:.3f} |"
        )
    report.extend([
        "", "## Variabilite inter-seeds", "",
        "Sample standard deviation, ddof=1, sur trois seeds independants.",
        "Tous les autres indicateurs, notamment diagnostics et cout, ont leurs",
        "moyenne, sample SD et bornes dans `cross_seed_all_metrics.json`.",
        "",
        "| Arm | Metric | Mean s | Sample SD s | Min s | Max s |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for arm in ARMS:
        for key in ("best_mean_makespan", "final_mean_makespan",
                    "median_final_nine_mean_makespan", "best_to_final_degradation_seconds"):
            values = cross_seed[arm][key]
            report.append(
                f"| {arm} | {key} | {values['mean']:.6f} | "
                f"{values['sample_standard_deviation']:.6f} | "
                f"{values['minimum']:.6f} | {values['maximum']:.6f} |"
            )
    report.extend([
        "", "## Criteres predeclares et recommandation", "",
        "Screening : completion integrale, final meilleur que A dans au moins",
        "deux seeds sur trois et amelioration moyenne appariee d'au moins 5%.",
        "Sustained : mediane finale meilleure dans au moins deux seeds sur",
        "trois et aucune deterioration de completion. Aucun seuil modifie.",
        "",
        "| Arm | Mean paired improvement vs A % | Screening | Sustained |",
        "|---|---:|---|---|",
    ])
    for arm in ("B_mixed", "C_decay"):
        row = screening[arm]
        report.append(
            f"| {arm} | {row['mean_paired_seed_improvement_percent']:.6f} | "
            f"{row['screening_pass']} | {row['sustained_performance_pass']} |"
        )
    if recommended:
        report.extend([
            "",
            f"Recommandation development : **{recommended}**, admissible aux deux",
            "criteres predeclares. Si plusieurs interventions sont admissibles,",
            "cette recommandation privilegie la plus faible moyenne inter-seeds",
            "des medianes sustained; ce departage est descriptif, non un nouveau",
            "test confirmatoire ni un changement des criteres de screening.",
            "Conserver le checkpoint-selection rule approuve : completion",
            "maximale, puis minimum de mean makespan sur le development fixe,",
            "puis premier checkpoint en cas d'egalite. Le jugement de protocole",
            "reste conditionne a la performance sustained, pas au meilleur point isole.",
        ])
    else:
        report.extend([
            "",
            "**Aucune intervention ne satisfait simultanement les deux criteres.**",
            "Ne pas promouvoir B ou C comme protocole stabilise. Conserver A",
            "comme reference controlee, sans revendiquer sa stabilite ni choisir",
            "un gagnant sur le seul best checkpoint. Aucun nouveau training",
            "protocol, D_combined ou hyperparameter search n'est execute.",
            "Pour tout checkpoint development eventuellement retenu apres",
            "decision explicite, conserver le ranking completion-first approuve,",
            "puis minimum makespan et earliest tie; ne pas selectionner un seed",
            "uniquement sur son checkpoint le plus favorable.",
        ])
    report.extend([
        "", "## Figures", "",
        "PNG 300 dpi et PDF vectoriel dans `figures/`; titres et axes en anglais.",
        "Trajectoires individuelles et moyennes brutes, sans smoothing. Les bandes",
        "representent la sample SD entre seeds, pas un confidence interval.",
        "Les barres best/final/sustained montrent les trois seeds et mean +/- SD.",
        "Les figures size/delay donnent resultats finaux et comparaisons appariees;",
        "les lignes fines representent les seeds, les lignes epaisses les moyennes.",
        "",
    ])
    report.extend(f"- `{path.name}`" for path in sorted(figures.glob("*.png")))
    report.extend([
        "", "## Cout et limitations", "",
        f"- Temps wall-clock de campagne : {integrity_report['campaign_elapsed_wall_clock_seconds']:.3f} s "
        f"({integrity_report['campaign_elapsed_wall_clock_seconds']/3600:.3f} h), "
        "du metadata initial au dernier state.",
        f"- Somme des temps internes des runs : {integrity_report['sum_run_wall_clock_seconds']:.3f} s; "
        "exclut certains couts Git/manifestes entre runs.",
        "- Budget reel compare en episodes et transitions, pas uniquement en updates.",
        "- Trois seeds seulement : evidence descriptive; pas de superiorite statistique confirmee.",
        "- Un seul resource configuration; grille development reutilisee pour model selection.",
        "- Les 96 cas sont 32 DAGs repetes a trois delais, pas 96 DAGs independants.",
        "- Training synthetique; Montage development ne prouve pas une generalisation held-out.",
        "- Les gradients rapportes sont les diagnostics moyens stockes, pas chaque tensor gradient.",
        "- Aucune convergence, catastrophic forgetting ou cause de degradation demontree ici.",
        "- Aucun D_combined, GCN, MCTS, nouveau sweep, commit ou push automatique.",
        "- Arret avant Phase 10D; toute evaluation held-out exige une nouvelle approbation.",
    ])
    (output / "RAPPORT_PHASE10C.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    save_json(output / "analysis_output_hashes.json", {
        path.relative_to(output).as_posix(): digest(path)
        for path in sorted(output.rglob("*")) if path.is_file()
    })
    print(json.dumps({
        "output": str(output), "strongest_heuristic": heuristic,
        "heuristic_mean": baseline_mean, "integrity": integrity,
        "cross_seed": analysis["cross_seed_variability"],
        "screening": analysis["paired_vs_A_control"],
        "elapsed_since_preflight_seconds": time.time() - preflight["started_at_unix"],
    }, indent=2))


if __name__ == "__main__":
    main()
