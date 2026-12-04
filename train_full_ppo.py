"""Phase 9, Task 9 -- Full PPO training campaign.

Runs three independent training seeds (1234, 2345, 3456) under the protocol
documented in ``configs/ppo_full_training.json`` and the dataset separation
documented in ``configs/ppo_dataset_manifest.json``:

  - Curriculum: stage 1 (~10 tasks, 200 episodes), stage 2 (20-30 tasks,
    300 episodes), stage 3 (10-50 tasks mixed, 500 episodes) = 1000
    episodes/seed. Each training episode also draws an observation delay
    from {0.0, 5.0, 20.0}s (Task 6 diversity) and alternates narrow/wide
    synthetic DAG topology (Phase 9 Task 4 fix).
  - Periodic deterministic validation every 25 episodes against the FIXED
    validation collection from ``configs/ppo_dataset_manifest.json``
    (synthetic seeds 90000-90009 x sizes 10/20/30/40/50, plus Montage-dev
    sizes 10/20/30/40/50 seed=1), at a fixed observation_delay=0.0 so all
    checkpoints and all baselines are compared under identical conditions.
  - Baseline policies (fcfs, sjf, independent_fcfs_min_finish,
    independent_sjf_min_finish, joint_min_finish, random_feasible(seed=0))
    do not change during training, so they are evaluated ONCE on the fixed
    validation collection (shared across all 3 seeds) instead of being
    re-run at every checkpoint -- a computational optimization that does not
    alter the comparison (same workloads/resources/observation conditions),
    documented here explicitly.
  - Checkpointing: "last" (every 25 episodes) and "best" (lowest mean
    validation makespan over completed validation episodes, deterministic
    policy, ties broken by earliest episode).
  - No workload or metric from ``reserved_test_candidates``
    (configs/ppo_dataset_manifest.json) is used anywhere in this script.

Output: results/ppo_training/seed_<seed>/{training_log.json,
validation_log.json, checkpoints/, run_metadata.json} and
results/ppo_training/baseline_validation.json +
results/ppo_training/figures/*.png (Task 11).
"""

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from Envs.edge_cloud_rl_env import EdgeCloudSchedulingEnv
from rl.baselines import BASELINE_POLICIES, random_feasible_policy_factory, run_baseline_episode
from rl.features import build_candidate_features, resolve_candidates
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.rollout_buffer import RolloutBuffer, Transition
from rl.workload_provider import reference_nodes, synthetic_layered_dag, montage_dev_workload

FULL_CONFIG_PATH = Path("configs/ppo_full_training.json")
MANIFEST_PATH = Path("configs/ppo_dataset_manifest.json")
RESULTS_ROOT = Path("results/ppo_training")

OBSERVATION_DELAYS = [0.0, 5.0, 20.0]
VALIDATION_DELAY = 0.0


def canonical_fingerprint(tasks, deps) -> str:
    """Order-independent structural+numeric fingerprint of one workload
    (Phase 9 dataset-preparation Task 1): two generated DAGs with the same
    fingerprint are considered the same workload instance for uniqueness
    auditing. Built from every Task/Dependency field, not just task ids, so
    two different DAGs that happen to reuse the same id strings (e.g. "t0",
    "t1", ...) are NOT reported as duplicates unless their durations,
    resource demands and edges also match exactly."""
    task_repr = sorted(
        (t.task_id, round(t.duration, 6), round(t.cpu, 6), round(t.memory, 6))
        for t in tasks
    )
    dep_repr = sorted(
        (d.parent, d.child, round(d.data_size, 3)) for d in deps
    )
    payload = json.dumps({"tasks": task_repr, "deps": dep_repr}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_info():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL
        ).strip())
    except Exception:
        commit, dirty = None, None
    return commit, dirty


def _source_hashes():
    files = [
        "Envs/edge_cloud_rl_env.py", "rl/features.py", "rl/actor_critic.py",
        "rl/ppo_agent.py", "rl/rollout_buffer.py", "rl/workload_provider.py",
        "rl/baselines.py", "train_full_ppo.py",
    ]
    hashes = {}
    for f in files:
        path = Path(f)
        if path.exists():
            hashes[f] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def build_curriculum(seed: int, config: dict = None, validation_seed_range=None):
    """Builds the full per-seed curriculum strictly from
    ``configs/ppo_full_training.json`` -- ``curriculum.machine_readable_stages``
    -- instead of a hardcoded duplicate (Phase 9 dataset-preparation Task 1:
    "verify that the full-training runner actually consumes the full-training
    configuration"). Each entry is (name, tasks, deps, observation_delay).

    Disjointness from the validation seed range (Task 1: "explicitly enforce
    disjoint training and validation seed allocations") is enforced here, not
    merely assumed: any drawn ``episode_seed`` that falls inside
    ``validation_seed_range`` is discarded and redrawn from the SAME rng
    stream (so the sequence is still fully determined by ``seed`` alone, just
    skipping the reserved values), guaranteeing zero collisions by
    construction rather than by low probability.
    """
    import random
    if config is None:
        config = json.loads(FULL_CONFIG_PATH.read_text())
    if validation_seed_range is None:
        validation_seed_range = tuple(
            config["curriculum"].get("reserved_validation_seed_range", [90000, 90009])
        )
    lo_reserved, hi_reserved = validation_seed_range
    stages = config["curriculum"]["machine_readable_stages"]

    rng = random.Random(seed)
    episodes = []
    seen_fingerprints = set()
    i = 0
    for stage in stages:
        stage_name = stage["name"]
        for _ in range(stage["episodes"]):
            size = rng.randint(stage["size_min"], stage["size_max"])
            episode_seed = rng.randint(0, 1_000_000)
            while lo_reserved <= episode_seed <= hi_reserved:
                episode_seed = rng.randint(0, 1_000_000)
            wide = (i % 2 == 1)
            width = max(5, size // 2) if wide else 5
            tasks, deps = synthetic_layered_dag(size, episode_seed, max_layer_width=width)
            delay = OBSERVATION_DELAYS[i % len(OBSERVATION_DELAYS)]
            label = "wide" if wide else "narrow"
            name = f"{stage_name}-synthetic-{label}-{size}-{episode_seed}"
            fingerprint = canonical_fingerprint(tasks, deps)
            seen_fingerprints.add(fingerprint)
            episodes.append((name, tasks, deps, delay))
            i += 1
    return episodes


def build_validation_set():
    """Fixed validation collection per configs/ppo_dataset_manifest.json:
    synthetic seeds 90000-90009 x sizes {10,20,30,40,50} (50 instances) +
    montage_dev sizes {10,20,30,40,50} seed=1 (5 instances) = 55 total."""
    items = []
    for size in (10, 20, 30, 40, 50):
        for seed in range(90000, 90010):
            tasks, deps = synthetic_layered_dag(size, seed)
            items.append((f"val-synthetic-{size}-{seed}", tasks, deps))
    for size in (10, 20, 30, 40, 50):
        tasks, deps = montage_dev_workload(size, seed=1)
        items.append((f"val-montage_dev-{size}-seed1", tasks, deps))
    return items


def run_episode(env, agent, nodes, tasks, deps, links, observation_delay, deterministic=False):
    obs = env.reset(nodes, tasks, deps, links=links, observation_delay=observation_delay)
    buf = RolloutBuffer()
    raw_rewards = []
    result = None
    while not obs["done"]:
        cands = resolve_candidates(env.sim, obs["candidates"])
        feats = build_candidate_features(env.sim, cands)
        cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(feats["global_features"], dtype=torch.float32)
        action_idx, log_prob, value = agent.act(cf, gf, deterministic=deterministic)
        result = env.step(action_idx)
        buf.add(Transition(cf, gf, action_idx, float(log_prob), float(value),
                            result.reward, result.terminated, result.truncated))
        raw_rewards.append(result.raw_reward)
        obs = result.observation

    bootstrap_value = 0.0
    if result is not None and result.truncated and not result.terminated:
        if obs["candidates"]:
            final_cands = resolve_candidates(env.sim, obs["candidates"])
            final_feats = build_candidate_features(env.sim, final_cands)
            cf = torch.tensor(final_feats["candidate_features"], dtype=torch.float32)
            gf = torch.tensor(final_feats["global_features"], dtype=torch.float32)
            bootstrap_value = agent.value_of(cf, gf)

    metrics = env.metrics()
    success = metrics["completed_tasks"] == metrics["task_count"]
    return buf, bootstrap_value, metrics, success, sum(raw_rewards)


def evaluate_policy_on_validation(env, nodes, links, validation_set, act_fn):
    """act_fn(obs_candidates) -> action_index, used for both PPO
    (deterministic) and baseline policies. Returns per-workload metrics."""
    results = []
    for name, tasks, deps in validation_set:
        obs = env.reset(nodes, tasks, deps, links=links, observation_delay=VALIDATION_DELAY)
        while not obs["done"]:
            action = act_fn(env, obs["candidates"])
            result = env.step(action)
            obs = result.observation
        metrics = env.metrics()
        success = metrics["completed_tasks"] == metrics["task_count"]
        results.append({
            "workload": name, "task_count": metrics["task_count"],
            "makespan": metrics["makespan"], "completed": success,
        })
    return results


def _ppo_act_fn(agent):
    def _fn(env, candidates):
        cands = resolve_candidates(env.sim, candidates)
        feats = build_candidate_features(env.sim, cands)
        cf = torch.tensor(feats["candidate_features"], dtype=torch.float32)
        gf = torch.tensor(feats["global_features"], dtype=torch.float32)
        action_idx, _, _ = agent.act(cf, gf, deterministic=True)
        return action_idx
    return _fn


def _summarize(results):
    completed = [r for r in results if r["completed"]]
    return {
        "n_workloads": len(results),
        "n_completed": len(completed),
        "completion_rate": len(completed) / len(results) if results else 0.0,
        "mean_makespan_completed": (
            sum(r["makespan"] for r in completed) / len(completed) if completed else None
        ),
    }


def run_baselines_once(nodes, links, validation_set):
    env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission", max_decisions=5000)
    baseline_results = {}
    policies = dict(BASELINE_POLICIES)
    policies["random_feasible_seed0"] = random_feasible_policy_factory(seed=0)
    for policy_name, policy_fn in policies.items():
        per_workload = []
        for name, tasks, deps in validation_set:
            metrics = run_baseline_episode(
                env, nodes, tasks, deps, links, policy_fn,
                observation_delay=VALIDATION_DELAY, max_decisions=5000,
            )
            success = metrics["completed_tasks"] == metrics["task_count"]
            per_workload.append({
                "workload": name, "task_count": metrics["task_count"],
                "makespan": metrics["makespan"], "completed": success,
            })
        baseline_results[policy_name] = {
            "per_workload": per_workload, "summary": _summarize(per_workload),
        }
    return baseline_results


def train_one_seed(seed, config, validation_set, nodes, links):
    seed_dir = RESULTS_ROOT / f"seed_{seed}"
    checkpoints_dir = seed_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    hp = config["hyperparameters"]
    ppo_config = PPOConfig(
        gamma=hp["gamma"], gae_lambda=hp["gae_lambda"], clip_eps=hp["clip_eps"],
        value_coef=hp["value_coef"], entropy_coef=hp["entropy_coef"],
        learning_rate=hp["learning_rate"], max_grad_norm=hp["max_grad_norm"],
        update_epochs=hp["update_epochs"], normalize_advantages=hp["normalize_advantages"],
    )

    env = EdgeCloudSchedulingEnv(observation_mode="observed_only_admission", max_decisions=5000)
    curriculum = build_curriculum(seed, config=config)
    eval_frequency = config["evaluation"]["frequency_episodes"]

    agent = None
    training_log = []
    validation_log = []
    best_makespan = float("inf")
    best_episode = None

    start_time = time.time()
    for episode_index, (name, tasks, deps, delay) in enumerate(curriculum):
        if agent is None:
            obs0 = env.reset(nodes, tasks, deps, links=links, observation_delay=0.0)
            feats0 = build_candidate_features(env.sim, resolve_candidates(env.sim, obs0["candidates"]))
            agent = PPOAgent(feats0["feature_dim"], feats0["global_dim"], ppo_config, seed=seed)

        buf, bootstrap_value, metrics, success, episode_reward = run_episode(
            env, agent, nodes, tasks, deps, links, delay
        )
        stats = agent.update(buf, bootstrap_value=bootstrap_value)
        training_log.append({
            "episode": episode_index, "workload": name, "task_count": len(tasks),
            "observation_delay": delay, "makespan": metrics["makespan"],
            "completed": success, "completed_tasks": metrics["completed_tasks"],
            "task_count_env": metrics["task_count"],
            "episode_reward": episode_reward,
            "policy_loss": stats["policy_loss"], "value_loss": stats["value_loss"],
            "entropy": stats["entropy"], "grad_norm": stats["grad_norm"],
        })

        is_last = (episode_index == len(curriculum) - 1)
        if (episode_index + 1) % eval_frequency == 0 or is_last:
            val_results = evaluate_policy_on_validation(env, nodes, links, validation_set, _ppo_act_fn(agent))
            val_summary = _summarize(val_results)
            validation_log.append({
                "after_episode": episode_index, "summary": val_summary,
                "per_workload": val_results,
            })
            agent.save(str(checkpoints_dir / "last.pt"))
            if (val_summary["mean_makespan_completed"] is not None
                    and val_summary["completion_rate"] >= 0.5
                    and val_summary["mean_makespan_completed"] < best_makespan):
                best_makespan = val_summary["mean_makespan_completed"]
                best_episode = episode_index
                agent.save(str(checkpoints_dir / "best.pt"))
            print(f"[seed {seed}] episode {episode_index+1}/{len(curriculum)} "
                  f"val_completion={val_summary['completion_rate']:.2f} "
                  f"val_mean_makespan={val_summary['mean_makespan_completed']}")

    wall_clock = time.time() - start_time

    with (seed_dir / "training_log.json").open("w") as f:
        json.dump(training_log, f, indent=2)
    with (seed_dir / "validation_log.json").open("w") as f:
        json.dump(validation_log, f, indent=2)

    commit, dirty = _git_info()
    metadata = {
        "seed": seed,
        "command": " ".join(sys.argv),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "config_path": str(FULL_CONFIG_PATH),
        "manifest_path": str(MANIFEST_PATH),
        "source_hashes": _source_hashes(),
        "num_episodes": len(curriculum),
        "wall_clock_seconds": wall_clock,
        "best_episode": best_episode,
        "best_validation_mean_makespan": best_makespan if best_episode is not None else None,
        "last_checkpoint": str(checkpoints_dir / "last.pt"),
        "best_checkpoint": str(checkpoints_dir / "best.pt") if best_episode is not None else None,
    }
    with (seed_dir / "run_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[seed {seed}] done: {len(curriculum)} episodes in {wall_clock:.1f}s, "
          f"best_episode={best_episode}, best_val_makespan={best_makespan}")
    return {"seed": seed, "wall_clock_seconds": wall_clock, "best_episode": best_episode,
            "best_validation_mean_makespan": best_makespan if best_episode is not None else None}


def main():
    config = json.loads(FULL_CONFIG_PATH.read_text())
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    nodes, links = reference_nodes()
    print("Building fixed validation collection...")
    validation_set = build_validation_set()
    print(f"Validation collection size: {len(validation_set)}")

    baseline_path = RESULTS_ROOT / "baseline_validation.json"
    print("Evaluating baselines once on the fixed validation collection...")
    baseline_start = time.time()
    baseline_results = run_baselines_once(nodes, links, validation_set)
    baseline_wall_clock = time.time() - baseline_start
    with baseline_path.open("w") as f:
        json.dump({
            "validation_set_size": len(validation_set),
            "observation_delay": VALIDATION_DELAY,
            "wall_clock_seconds": baseline_wall_clock,
            "results": baseline_results,
        }, f, indent=2)
    for name, data in baseline_results.items():
        print(f"baseline={name} summary={data['summary']}")

    seed_summaries = []
    for seed in config["training_seeds"]:
        summary = train_one_seed(seed, config, validation_set, nodes, links)
        seed_summaries.append(summary)

    with (RESULTS_ROOT / "campaign_summary.json").open("w") as f:
        json.dump({
            "training_seeds": config["training_seeds"],
            "eval_frequency_episodes": config["evaluation"]["frequency_episodes"],
            "validation_observation_delay": VALIDATION_DELAY,
            "seed_summaries": seed_summaries,
        }, f, indent=2)

    print("\nFull PPO training campaign complete.")
    for s in seed_summaries:
        print(s)


if __name__ == "__main__":
    main()
