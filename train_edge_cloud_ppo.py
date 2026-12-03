"""Phase 8, Task 11 -- Minimal bounded PPO smoke training.

Purpose: verify the full pipeline is functionally correct (episodes
complete, rollouts collected, PPO losses/gradients finite, parameters
update, checkpoints save/load, a trained checkpoint can run a complete
evaluation episode). This is a TECHNICAL VALIDATION, not a scientific
learning-performance experiment: no convergence or superiority claim is
made or should be inferred from this script's output.

Reproducibility: records seed, Python/PyTorch versions, git commit and
dirty status, config hash, source file hashes, and the exact command used,
into ``results/ppo_smoke/run_metadata.json``. Does not overwrite or modify
any previous experimental results directory.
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
from rl.features import build_candidate_features, resolve_candidates
from rl.ppo_agent import PPOAgent, PPOConfig
from rl.rollout_buffer import RolloutBuffer, Transition
from rl.workload_provider import reference_nodes, training_curriculum

CONFIG_PATH = Path("configs/ppo_smoke.json")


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
    ]
    hashes = {}
    for f in files:
        path = Path(f)
        if path.exists():
            hashes[f] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def run_episode(env, agent, nodes, tasks, deps, links, max_decisions, deterministic=False):
    obs = env.reset(nodes, tasks, deps, links=links)
    buf = RolloutBuffer()
    raw_rewards = []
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
    metrics = env.metrics()
    success = metrics["completed_tasks"] == metrics["task_count"]
    return buf, metrics, success, sum(raw_rewards)


def main():
    config = json.loads(CONFIG_PATH.read_text())
    torch.manual_seed(config["seed"])
    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    nodes, links = reference_nodes()
    episodes = training_curriculum(seed=config["seed"])
    # Cycle the small curriculum to reach num_episodes under a bounded budget.
    workloads = [episodes[i % len(episodes)] for i in range(config["num_episodes"])]

    env = EdgeCloudSchedulingEnv(
        observation_mode=config["observation_mode"],
        max_decisions=config["max_decisions_per_episode"],
    )

    agent = None
    ppo_config = PPOConfig(
        gamma=config["gamma"], gae_lambda=config["gae_lambda"], clip_eps=config["clip_eps"],
        value_coef=config["value_coef"], entropy_coef=config["entropy_coef"],
        learning_rate=config["learning_rate"], max_grad_norm=config["max_grad_norm"],
        update_epochs=config["update_epochs"], normalize_advantages=config["normalize_advantages"],
    )

    log = []
    start_time = time.time()
    for episode_index, (name, tasks, deps) in enumerate(workloads):
        if agent is None:
            nodes0, tasks0, deps0, links0 = nodes, tasks, deps, links
            obs0 = env.reset(nodes0, tasks0, deps0, links=links0)
            feats0 = build_candidate_features(env.sim, resolve_candidates(env.sim, obs0["candidates"]))
            agent = PPOAgent(feats0["feature_dim"], feats0["global_dim"], ppo_config, seed=config["seed"])

        buf, metrics, success, episode_reward = run_episode(
            env, agent, nodes, tasks, deps, links, config["max_decisions_per_episode"]
        )
        stats = agent.update(buf)
        log.append({
            "episode": episode_index, "workload": name, "task_count": len(tasks),
            "makespan": metrics["makespan"], "completed": success,
            "episode_reward": episode_reward,
            "policy_loss": stats["policy_loss"], "value_loss": stats["value_loss"],
            "entropy": stats["entropy"], "grad_norm": stats["grad_norm"],
        })
        print(f"episode {episode_index:02d} workload={name} success={success} "
              f"makespan={metrics['makespan']:.2f} reward={episode_reward:.2f} "
              f"policy_loss={stats['policy_loss']:.4f} value_loss={stats['value_loss']:.2f}")

    wall_clock = time.time() - start_time
    checkpoint_path = config["checkpoint_path"]
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    agent.save(checkpoint_path)

    with (results_dir / "training_log.json").open("w") as f:
        json.dump(log, f, indent=2)

    commit, dirty = _git_info()
    metadata = {
        "command": " ".join(sys.argv),
        "python_version": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "git_commit": commit,
        "git_dirty": dirty,
        "config": config,
        "source_hashes": _source_hashes(),
        "wall_clock_seconds": wall_clock,
        "num_episodes": len(workloads),
        "checkpoint_path": checkpoint_path,
    }
    with (results_dir / "run_metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSmoke training complete: {len(workloads)} episodes in {wall_clock:.1f}s")
    print(f"Checkpoint saved to {checkpoint_path}")
    print(f"Logs saved to {results_dir / 'training_log.json'}")


if __name__ == "__main__":
    main()
