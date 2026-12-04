"""Reproduce the Phase 10 development-only audit; never reads held-out traces."""
import csv
import argparse
import hashlib
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.baselines import BASELINE_POLICIES, random_feasible_policy_factory
from rl.ppo_agent import PPOAgent
from rl.workload_provider import montage_dev_workload, reference_nodes, synthetic_layered_dag
from train_full_ppo import _ppo_act_fn, build_curriculum, canonical_fingerprint

ROOT = Path("results/phase10_diagnostics")
PHASE9 = Path("results/ppo_training")
SEEDS = (1234, 2345, 3456)
SIZES = (10, 20, 30, 40, 50)
VALIDATION_SEEDS = (90000, 90001, 90002)
DELAYS = (0.0, 5.0, 20.0)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No data for {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def development_workloads():
    workloads = []
    for size in SIZES:
        for topology in ("narrow", "wide"):
            for seed in VALIDATION_SEEDS:
                width = 5 if topology == "narrow" else max(5, size // 2)
                tasks, deps = synthetic_layered_dag(size, seed, max_layer_width=width)
                workloads.append((f"synthetic-{topology}-{size}-{seed}",
                                  "synthetic", topology, size, seed, tasks, deps))
        tasks, deps = montage_dev_workload(size, 1)
        workloads.append((f"montage-dev-{size}-1", "montage_dev", "trace", size, 1, tasks, deps))
    return workloads


def evaluate(env, nodes, links, tasks, deps, delay, policy):
    obs = env.reset(nodes, tasks, deps, links=links, observation_delay=delay)
    last = None
    while not obs["done"]:
        last = env.step(policy(env, obs["candidates"]))
        obs = last.observation
    metrics = env.metrics()
    return {
        "completed": metrics["completed_tasks"] == metrics["task_count"],
        "completed_tasks": metrics["completed_tasks"],
        "makespan": metrics["makespan"],
        "terminated": last.terminated if last is not None else env._terminated,
        "truncated": last.truncated if last is not None else env._truncated,
    }


def checkpoint_rank(results):
    """Higher completion count wins; lower completed-case mean breaks ties."""
    completed = [r["makespan"] for r in results if r["completed"]]
    return (len(completed), -statistics.mean(completed) if completed else -math.inf)


def audit_phase9():
    episode_rows, validation_rows, transition_rows, source_rows = [], [], [], []
    config = load_json("configs/ppo_full_training.json")
    all_fingerprints = set()
    for seed in SEEDS:
        path = PHASE9 / f"seed_{seed}"
        md = load_json(path / "run_metadata.json")
        training = load_json(path / "training_log.json")
        validations = load_json(path / "validation_log.json")
        curriculum = build_curriculum(seed, config)
        if len(training) != len(curriculum):
            raise ValueError("Phase 9 training log and reconstructed curriculum differ")
        fingerprints = []
        for row, (name, tasks, deps, delay) in zip(training, curriculum):
            if row["workload"] != name or row["observation_delay"] != delay or row["task_count"] != len(tasks):
                raise ValueError(f"Curriculum mismatch: {seed}, {row['episode']}")
            fingerprint = canonical_fingerprint(tasks, deps)
            fingerprints.append(fingerprint)
            if fingerprint in all_fingerprints:
                raise ValueError("Duplicate training fingerprint")
            all_fingerprints.add(fingerprint)
            fields = ("episode", "workload", "task_count", "observation_delay",
                      "makespan", "episode_reward", "policy_loss", "value_loss",
                      "entropy", "grad_norm", "completed")
            out = {"seed": seed, **{key: row[key] for key in fields},
                   "fingerprint": fingerprint, "topology": name.split("-")[2]}
            episode_rows.append(out)
        for entry in validations:
            for item in entry["per_workload"]:
                validation_rows.append({"seed": seed, "after_episode_count": entry["after_episode"] + 1,
                                        **item})
        for boundary in (200, 500):
            for checkpoint in (boundary - 25, boundary, boundary + 25):
                entries = [e for e in validations if e["after_episode"] + 1 == checkpoint]
                if len(entries) != 1:
                    raise ValueError("Expected historical checkpoint entry missing")
                transition_rows.append({"seed": seed, "boundary": boundary,
                                        "checkpoint": checkpoint,
                                        **entries[0]["summary"]})
        for name, recorded in md["source_hashes"].items():
            path_now = Path(name)
            source_rows.append({"seed": seed, "path": name, "recorded_sha256": recorded,
                                "current_sha256": digest(path_now) if path_now.exists() else "",
                                "match_bytes": path_now.exists() and digest(path_now) == recorded})
    write_csv(ROOT / "phase9_episodes.csv", episode_rows)
    write_csv(ROOT / "phase9_validation_per_workload.csv", validation_rows)
    write_csv(ROOT / "phase9_transition_checkpoints.csv", transition_rows)
    write_csv(ROOT / "phase9_source_hashes.csv", source_rows)
    manifest = {
        "phase9_recorded_git_commit": load_json(PHASE9 / "seed_1234/run_metadata.json")["git_commit"],
        "phase9_recorded_git_dirty": load_json(PHASE9 / "seed_1234/run_metadata.json")["git_dirty"],
        "current_git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "note": "Current hashes are not proof of unrecorded execution-time config hashes.",
        "current_hashes": {str(p): digest(p) for p in [
            Path("configs/ppo_full_training.json"), Path("configs/ppo_dataset_manifest.json"),
            Path("configs/edge_cloud_pegasus_c_constrained.json"), Path("datasets/pegasus/montage.json"),
            Path("train_full_ppo.py")]},
        "phase9_checkpoints": {str(p): digest(p) for s in SEEDS
                               for p in sorted((PHASE9 / f"seed_{s}" / "checkpoints").glob("*.pt"))},
        "training_fingerprints": len(all_fingerprints),
        "phase9_episode_rows": len(episode_rows),
        "phase9_failed_completion_count": sum(not r["completed"] for r in episode_rows),
        "phase9_truncation_count": None,
    }
    (ROOT / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for field in ("makespan", "episode_reward", "policy_loss", "value_loss", "entropy", "grad_norm"):
        if any(not math.isfinite(r[field]) for r in episode_rows):
            raise ValueError(f"Nonfinite Phase 9 {field}")
    return episode_rows, validation_rows


def evaluate_development():
    workloads = development_workloads()
    training = set()
    for seed in SEEDS:
        for _, tasks, deps, _ in build_curriculum(seed):
            training.add(canonical_fingerprint(tasks, deps))
    for name, _, _, _, _, tasks, deps in workloads:
        if canonical_fingerprint(tasks, deps) in training:
            raise ValueError(f"Development workload overlaps training: {name}")
    nodes, links = reference_nodes()
    env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission", max_decisions=5000)
    manifest = [{"workload": name, "source": source, "topology": topology,
                 "size": size, "generator_seed": seed,
                 "fingerprint": canonical_fingerprint(tasks, deps)}
                for name, source, topology, size, seed, tasks, deps in workloads]
    write_csv(ROOT / "development_workloads.csv", manifest)
    policies = [(name, policy) for name, policy in BASELINE_POLICIES.items()]
    for seed in SEEDS:
        for label in ("best", "last"):
            agent = PPOAgent.load(str(PHASE9 / f"seed_{seed}" / "checkpoints" / f"{label}.pt"))
            policies.append((f"ppo_{seed}_{label}", _ppo_act_fn(agent)))
    rows = []
    for name, source, topology, size, seed, tasks, deps in workloads:
        for delay in DELAYS:
            for policy_name, policy in policies + [("random_feasible_seed0", None)]:
                # Reset a deterministic per-case random stream for paired reruns.
                random_seed = int(hashlib.sha256(f"{name}:{delay}:0".encode()).hexdigest()[:16], 16)
                actual_policy = random_feasible_policy_factory(random_seed) if policy is None else policy
                result = evaluate(env, nodes, links, tasks, deps, delay, actual_policy)
                rows.append({"workload": name, "source": source, "topology": topology,
                             "size": size, "generator_seed": seed, "delay": delay,
                             "policy": policy_name, **result})
    write_csv(ROOT / "development_per_case.csv", rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["policy"], row["source"], row["topology"], row["size"], row["delay"])].append(row)
    summaries = []
    for (policy, source, topology, size, delay), cases in sorted(grouped.items()):
        completed = [r["makespan"] for r in cases if r["completed"]]
        summaries.append({"policy": policy, "source": source, "topology": topology,
                          "size": size, "delay": delay, "cases": len(cases),
                          "completed": len(completed),
                          "mean_makespan_completed": statistics.mean(completed) if completed else "",
                          "truncated": sum(r["truncated"] for r in cases)})
    write_csv(ROOT / "development_by_condition.csv", summaries)
    return rows


def plot(episodes, validations, development):
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for seed in SEEDS:
        sub = [r for r in episodes if r["seed"] == seed]
        axes[0].plot([r["episode"] + 1 for r in sub], [r["makespan"] for r in sub], alpha=.3, label=str(seed))
        axes[1].plot([r["episode"] + 1 for r in sub], [r["grad_norm"] for r in sub], alpha=.3)
        grouped = defaultdict(list)
        for row in validations:
            if row["seed"] == seed and row["completed"]:
                grouped[row["after_episode_count"]].append(row["makespan"])
        axes[2].plot(sorted(grouped), [statistics.mean(grouped[x]) for x in sorted(grouped)], label=str(seed))
    for ax in axes:
        for boundary in (200, 500):
            ax.axvline(boundary, color="grey", linestyle="--")
    axes[0].set_ylabel("Training makespan (s)")
    axes[1].set_ylabel("Mean pre-clip gradient norm")
    axes[2].set_ylabel("Fixed validation makespan (s)")
    axes[2].set_xlabel("Completed training episodes")
    axes[0].legend(title="Seed")
    fig.tight_layout()
    fig.savefig(ROOT / "phase9_instability.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    for name in sorted({r["policy"] for r in development if r["policy"].startswith("ppo_")}):
        means = [statistics.mean([r["makespan"] for r in development
                                  if r["policy"] == name and r["size"] == size and r["completed"]])
                 for size in SIZES]
        ax.plot(SIZES, means, marker="o", label=name)
    ax.set_xlabel("Workflow size")
    ax.set_ylabel("Development makespan (completed cases, s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "development_checkpoint_sizes.png", dpi=150)
    plt.close(fig)


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    episodes, validations = audit_phase9()
    development = evaluate_development()
    plot(episodes, validations, development)
    print(f"Development evaluation: {len(development)} policy/case results in {ROOT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT,
                        help="New output directory; must not already exist")
    ROOT = parser.parse_args().output
    main()
